"""Deterministic repair beams with per-request limits and checkpoint-bound caching."""

from dataclasses import asdict, replace
import time

from baseline.common.executor import normalize_actions
from baseline.common.inference import (
    BudgetStoppingCriteria,
    Prediction,
    autocast_context,
    decode_prediction,
)
from improve_repair.action_decoding.constraints import ACTIONS, ActionGrammar
from baseline.common.training_config import digest, read_json, write_json


class RepairPredictor:
    """Generate either three or six candidates without sampling or map access."""

    def __init__(self, model, tokenizer, identity, cache, budget=None,
                 source_tokens=512, target_tokens=256):
        self.model, self.tokenizer = model, tokenizer
        self.identity, self.cache, self.budget = identity, cache, budget
        self.source_tokens, self.target_tokens = source_tokens, target_tokens
        self.device = next(model.parameters()).device
        self.calls = self.hits = self.tokens = 0
        self.seconds = 0.0
        self.grammars = {}
        self.token_limits = {}

    def _token_limit(self, max_actions):
        """Bound an action-only suffix, including its terminating EOS token.

        The shared grammar verifies action-token composability when used. The
        bound also prevents requesting an unnecessarily long unconstrained
        continuation; final action-count and grammar checks remain explicit.
        """
        if max_actions not in self.token_limits:
            initial = {
                action: tuple(self.tokenizer.encode(action, add_special_tokens=False))
                for action in ACTIONS
            }
            initial_length = max(map(len, initial.values()))
            continuation_length = max(
                len(self.tokenizer.encode(f"{first} {second}", add_special_tokens=False))
                - len(initial[first])
                for first in ACTIONS for second in ACTIONS
            )
            if initial_length < 1 or continuation_length < 1:
                raise ValueError("Action tokenization must have nonempty composable words")
            self.token_limits[max_actions] = min(
                self.target_tokens,
                initial_length + (max_actions - 1) * continuation_length + 1,
            )
        return self.token_limits[max_actions]

    def __call__(self, prompt, *, constrained=False, forbidden_first=None,
                 max_actions=72, num_candidates=3):
        import torch
        from transformers import StoppingCriteriaList

        if type(num_candidates) is not int or num_candidates not in (3, 6):
            raise ValueError("num_candidates must be 3 or 6")
        if type(max_actions) is not int or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if forbidden_first is not None and not constrained:
            raise ValueError("A forbidden action requires grammar constraints")
        max_new_tokens = self._token_limit(max_actions)
        request = {
            'schema': 'gridpath.repair_iterative_after_multitask_v3.inference.v1',
            'identity': self.identity,
            'prompt': prompt,
            'constrained': constrained,
            'forbidden_first': forbidden_first,
            'num_beams': num_candidates,
            'num_return_sequences': num_candidates,
            'length_penalty': 1.,
            'early_stopping': True,
            'max_actions': max_actions,
            'source_tokens': self.source_tokens,
            'target_tokens': self.target_tokens,
            'max_new_tokens': max_new_tokens,
            'device_type': self.device.type,
            'precision': 'bf16' if self.device.type == 'cuda' else 'fp32',
        }
        path = self.cache / (digest(request) + '.json')
        if path.exists():
            saved = read_json(path)
            if saved['request'] != request or len(saved['predictions']) != num_candidates:
                raise ValueError("Repair cache identity or candidate-count mismatch")
            self.hits += 1
            return [Prediction(**prediction) for prediction in saved['predictions']]

        encoded = self.tokenizer(prompt, truncation=False, return_tensors='pt')
        if encoded.input_ids.shape[1] > self.source_tokens:
            result = [Prediction('', 0, 'source_limit') for _ in range(num_candidates)]
        else:
            if self.budget:
                self.budget.check(reserve_seconds=35)
            extra = {}
            if constrained:
                key = (max_actions, forbidden_first)
                if key not in self.grammars:
                    self.grammars[key] = ActionGrammar(
                        self.tokenizer, max_actions=max_actions,
                        forbidden_first=forbidden_first,
                    )
                grammar = self.grammars[key]

                def allowed(batch_id, ids):
                    try:
                        return grammar(batch_id, ids)
                    except ValueError:
                        # Terminate a dead beam; final rows are checked strictly.
                        return [self.tokenizer.eos_token_id]

                extra['prefix_allowed_tokens_fn'] = allowed
            if self.budget:
                extra['stopping_criteria'] = StoppingCriteriaList([
                    BudgetStoppingCriteria(self.budget),
                ])
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            self.model.eval()
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            began = time.perf_counter()
            with torch.inference_mode(), autocast_context(
                    self.device, 'bf16' if self.device.type == 'cuda' else 'fp32'):
                sequences = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=num_candidates,
                    num_return_sequences=num_candidates,
                    early_stopping=True,
                    length_penalty=1.,
                    forced_eos_token_id=None,
                    use_cache=True,
                    no_repeat_ngram_size=0,
                    repetition_penalty=1.,
                    **extra,
                )
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            self.seconds += time.perf_counter() - began
            if self.budget:
                # Interrupted calls are resumable, rather than cached failures.
                self.budget.check(reserve_seconds=30)
            if len(sequences) != num_candidates:
                raise ValueError("Generator returned an unexpected candidate count")
            result = []
            for row in sequences:
                prediction = decode_prediction(self.tokenizer, row.tolist(), max_new_tokens)
                if len(normalize_actions(prediction.text)) > max_actions:
                    prediction = replace(
                        prediction, failure=prediction.failure or 'action_limit',
                    )
                if constrained:
                    try:
                        grammar(0, row)
                    except ValueError:
                        prediction = replace(prediction, failure='beam_constraint_failure')
                result.append(prediction)
            self.calls += 1
            self.tokens += sum(prediction.generated_tokens for prediction in result)
        write_json(path, {
            'request': request,
            'predictions': [asdict(prediction) for prediction in result],
        })
        return result
