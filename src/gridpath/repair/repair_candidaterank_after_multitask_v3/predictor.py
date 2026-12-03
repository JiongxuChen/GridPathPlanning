"""One-call T5 inference with constraint-aware, checkpoint-bound caching."""
from dataclasses import asdict
import time

from ..inference import Prediction, autocast_context, decode_prediction, BudgetStoppingCriteria
from ..training_config import digest, read_json, write_json
from ..repair_first_action_v3.constraints import ActionGrammar


class RepairPredictor:
    def __init__(self, model, tokenizer, identity, cache, budget=None,
                 source_tokens=512, target_tokens=256):
        self.model, self.tokenizer = model, tokenizer
        self.identity, self.cache, self.budget = identity, cache, budget
        self.source_tokens, self.target_tokens = source_tokens, target_tokens
        self.device = next(model.parameters()).device
        self.calls = self.hits = self.tokens = 0
        self.seconds = 0.0
        self.grammars = {}

    def __call__(self, prompt, *, constrained=False, forbidden_first=None, max_actions=72):
        import torch
        from transformers import StoppingCriteriaList

        request = {
            'schema': 'gridpath.repair_candidaterank_after_multitask_v3.inference.v2', 'identity': self.identity,
            'prompt': prompt, 'constrained': constrained, 'forbidden_first': forbidden_first,
            'num_beams':3,'num_return_sequences':3,'length_penalty':1.,'early_stopping':True,
            'max_actions': max_actions, 'source_tokens': self.source_tokens,
            'target_tokens': self.target_tokens, 'device_type': self.device.type,
            'precision': 'bf16' if self.device.type == 'cuda' else 'fp32',
        }
        if forbidden_first is not None and not constrained:
            raise ValueError('A forbidden action requires grammar constraints')
        path = self.cache / (digest(request) + '.json')
        if path.exists():
            saved = read_json(path)
            if saved['request'] != request:
                raise ValueError('Repair cache identity mismatch')
            self.hits += 1
            return [Prediction(**p) for p in saved['predictions']]
        encoded = self.tokenizer(prompt, truncation=False, return_tensors='pt')
        if encoded.input_ids.shape[1] > self.source_tokens:
            result = Prediction('', 0, 'source_limit')
        else:
            if self.budget:
                self.budget.check(reserve_seconds=35)
            extra = {}
            if constrained:
                key = (max_actions, forbidden_first)
                if key not in self.grammars:
                    self.grammars[key] = ActionGrammar(
                        self.tokenizer, max_actions=max_actions, forbidden_first=forbidden_first)
                grammar=self.grammars[key]
                def allowed(batch_id,ids):
                    try:return grammar(batch_id,ids)
                    except ValueError:
                        # Beam search可能延伸负无穷分数的死分支；不让它重新获得有限分数。
                        # 返回EOS以终止该分支，所有最终序列下方再次严格校验。
                        return [self.tokenizer.eos_token_id]
                extra['prefix_allowed_tokens_fn'] = allowed
            if self.budget:
                extra['stopping_criteria'] = StoppingCriteriaList([BudgetStoppingCriteria(self.budget)])
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            self.model.eval()
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            began = time.perf_counter()
            with torch.inference_mode(), autocast_context(
                    self.device, 'bf16' if self.device.type == 'cuda' else 'fp32'):
                sequence = self.model.generate(
                    **encoded, max_new_tokens=self.target_tokens, do_sample=False,
                    num_beams=3,num_return_sequences=3,early_stopping=True,length_penalty=1., forced_eos_token_id=None, use_cache=True,
                    no_repeat_ngram_size=0, repetition_penalty=1., **extra)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            self.seconds += time.perf_counter() - began
            if self.budget:
                # A wall-time interruption is resumable, not a model failure to cache.
                self.budget.check(reserve_seconds=30)
            result=[]
            for row in sequence:
                prediction=decode_prediction(self.tokenizer,row.tolist(),self.target_tokens)
                if constrained:
                    try:grammar(0,row)
                    except ValueError:prediction=Prediction(prediction.text,prediction.generated_tokens,'beam_constraint_failure')
                result.append(prediction)
            self.calls += 1
            self.tokens += sum(p.generated_tokens for p in result)
        if isinstance(result,Prediction):result=[result]*3
        write_json(path, {'request': request, 'predictions': [asdict(p) for p in result]})
        return result
