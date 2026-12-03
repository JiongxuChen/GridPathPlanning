"""CPU-only inference-contract tests for iterative repair's three/six beams."""

import pytest
import torch
from transformers import BatchEncoding

from gridpath.repair_iterative_after_multitask_pathwise_v3.predictor import RepairPredictor


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2
    all_special_ids = [0, 1, 2]
    words = {'up': (10, 11), 'down': (10, 12), 'left': (13,), 'right': (14, 15)}

    def __init__(self, source_length=2):
        self.source_length = source_length

    def encode(self, text, add_special_tokens=False):
        return [token for word in text.split() for token in self.words[word]]

    def decode(self, tokens, **kwargs):
        words, tokens = [], list(tokens)
        while tokens:
            for word, spelling in self.words.items():
                if tokens[:len(spelling)] == list(spelling):
                    words.append(word)
                    tokens = tokens[len(spelling):]
                    break
            else:
                return '<bad>'
        return ' '.join(words)

    def __call__(self, text, **kwargs):
        return BatchEncoding({
            'input_ids': torch.full((1, self.source_length), 4),
            'attention_mask': torch.ones((1, self.source_length), dtype=torch.long),
        })


class Model(torch.nn.Module):
    def __init__(self, row=(0, 10, 11, 1)):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.row, self.requests = row, []

    def generate(self, **kwargs):
        assert not self.training
        assert not torch.is_grad_enabled()
        self.requests.append(kwargs)
        return torch.tensor([self.row] * kwargs['num_return_sequences'])


def test_three_and_six_beams_have_separate_full_identity_cache(tmp_path):
    model = Model()
    predictor = RepairPredictor(model, Tokenizer(), {'sha256': 'weights-a'}, tmp_path)
    three = predictor('same prompt', constrained=True, max_actions=3)
    six = predictor('same prompt', constrained=True, max_actions=3, num_candidates=6)
    assert len(three) == 3 and len(six) == 6
    assert all(prediction.text == 'up' and prediction.failure is None for prediction in three + six)
    assert predictor('same prompt', constrained=True, max_actions=3) == three
    assert predictor('same prompt', constrained=True, max_actions=3, num_candidates=6) == six
    assert predictor.calls == 2 and predictor.hits == 2
    assert predictor.tokens == 27 and predictor.seconds >= 0
    assert len(list(tmp_path.glob('*.json'))) == 2
    assert [request['num_beams'] for request in model.requests] == [3, 6]
    assert all(request['do_sample'] is False for request in model.requests)
    assert all(request['max_new_tokens'] == 7 for request in model.requests)
    changed = RepairPredictor(model, Tokenizer(), {'sha256': 'weights-b'}, tmp_path)
    changed('same prompt', constrained=True, max_actions=3)
    assert changed.calls == 1 and changed.hits == 0
    assert len(list(tmp_path.glob('*.json'))) == 3


@pytest.mark.parametrize('count', [3, 6])
def test_source_limit_produces_exact_candidate_count_without_model_call(tmp_path, count):
    model = Model()
    predictor = RepairPredictor(model, Tokenizer(source_length=5), 'weights', tmp_path, source_tokens=4)
    result = predictor('long prompt', constrained=True, num_candidates=count)
    assert len(result) == count
    assert all(prediction.failure == 'source_limit' for prediction in result)
    assert not model.requests and predictor.calls == 0 and predictor.tokens == 0
    assert predictor('long prompt', constrained=True, num_candidates=count) == result
    assert predictor.hits == 1


def test_forbidden_action_and_post_eos_tokens_fail_strict_final_check(tmp_path):
    model = Model()
    predictor = RepairPredictor(model, Tokenizer(), 'weights', tmp_path)
    result = predictor('fixture', constrained=True, forbidden_first='up', num_candidates=6)
    assert len(result) == 6
    assert all(prediction.failure == 'beam_constraint_failure' for prediction in result)
    model.row = (0, 10, 11, 1, 13)
    result = predictor('different prompt', constrained=True)
    assert all(prediction.failure == 'beam_constraint_failure' for prediction in result)


def test_truncation_and_action_limit_are_not_silently_accepted(tmp_path):
    no_eos = RepairPredictor(Model(row=(0, 10, 11)), Tokenizer(), 'weights', tmp_path / 'no-eos')
    assert all(prediction.failure == 'token_limit' for prediction in no_eos('fixture', constrained=True))
    too_long = RepairPredictor(Model(row=(0, 13, 13, 13, 1)), Tokenizer(), 'weights', tmp_path / 'actions')
    assert all(prediction.failure == 'action_limit' for prediction in too_long('fixture', max_actions=2))
    capped = RepairPredictor(Model(), Tokenizer(), 'weights', tmp_path / 'cap', target_tokens=4)
    capped('fixture', max_actions=72)
    assert capped.model.requests[0]['max_new_tokens'] == 4


@pytest.mark.parametrize('count', [0, 1, 2, 4, 5, 7, True, 3.0, '3'])
def test_unsupported_candidate_count_is_rejected_before_generation(tmp_path, count):
    predictor = RepairPredictor(Model(), Tokenizer(), 'weights', tmp_path)
    with pytest.raises(ValueError, match='3 or 6'):
        predictor('fixture', num_candidates=count)
    assert not predictor.model.requests
    assert not list(tmp_path.glob('*.json'))


def test_forbidden_action_requires_constraints(tmp_path):
    predictor = RepairPredictor(Model(), Tokenizer(), 'weights', tmp_path)
    with pytest.raises(ValueError, match='grammar constraints'):
        predictor('fixture', forbidden_first='up')


def test_actual_tiny_transformer_six_beam_decode(tmp_path):
    """随机微型CPU T5验证真实generate的六beam接口，不接触预训练权重或GPU。"""
    import torch
    from transformers import T5Config,T5ForConditionalGeneration
    from test_repair_candidaterank_after_multitask import Tokenizer
    from gridpath.repair_iterative_after_multitask_pathwise_v3.predictor import RepairPredictor
    torch.manual_seed(42)
    network=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=8,d_ff=16,d_kv=4,
        num_layers=1,num_decoder_layers=1,num_heads=2,pad_token_id=0,eos_token_id=1,
        decoder_start_token_id=0)).eval()
    predictor=RepairPredictor(network,Tokenizer(),'tiny_cpu',tmp_path,target_tokens=32)
    values=predictor('grid',constrained=True,forbidden_first='right',max_actions=2,num_candidates=6)
    assert len(values)==6
    assert predictor.calls==1
    assert all(v.failure is None and 1<=len(v.text.split())<=2 and not v.text.startswith('right') for v in values)
