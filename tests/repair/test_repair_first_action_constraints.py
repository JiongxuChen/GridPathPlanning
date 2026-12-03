"""CPU-only checks of the repair token grammar; no model downloads required."""

from itertools import product

import pytest

from gridpath.repair_first_action_v3.constraints import ACTIONS, ActionGrammar


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2
    all_special_ids = [0, 1, 2]

    def __init__(self, initial=None, continuation=None):
        self.initial = initial or {
            "up": (10, 11), "down": (10, 12), "left": (13,), "right": (14, 15),
        }
        self.continuation = continuation or {
            "up": (20, 21), "down": (20, 22), "left": (23,), "right": (24, 25),
        }

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        words = text.split(" ")
        tokens = self.initial[words[0]]
        for word in words[1:]:
            tokens += self.continuation[word]
        return list(tokens)


@pytest.mark.parametrize("forbidden", [None, *ACTIONS])
@pytest.mark.parametrize("max_actions", [1, 2, 3])
def test_all_next_tokens_match_the_complete_bounded_language(forbidden, max_actions):
    tokenizer = FakeTokenizer()
    grammar = ActionGrammar(tokenizer, max_actions, forbidden)
    expected = {}
    for length in range(1, max_actions + 1):
        for words in product(ACTIONS, repeat=length):
            if words[0] == forbidden:
                continue
            sequence = [0, *tokenizer.encode(" ".join(words)), 1]
            for end in range(1, len(sequence)):
                expected.setdefault(tuple(sequence[:end]), set()).add(sequence[end])
    for prefix, next_tokens in expected.items():
        assert grammar(0, prefix) == sorted(next_tokens)


def test_shared_prefix_does_not_exclude_other_first_actions_or_later_repeats():
    grammar = ActionGrammar(FakeTokenizer(), 2, "up")
    assert 10 in grammar(0, [0])  # down shares up's initial token.
    assert grammar(0, [0, 10]) == [12]
    assert 20 in grammar(0, [0, 10, 12])
    assert grammar(0, [0, 10, 12, 20]) == [21, 22]
    assert grammar(0, [0, 10, 12, 20, 21]) == [1]  # down up is allowed.


def test_word_that_is_a_token_prefix_of_another_word_keeps_both_states():
    initial = {"up": (10,), "down": (10, 11), "left": (12,), "right": (13,)}
    continuation = {"up": (20,), "down": (20, 21), "left": (22,), "right": (23,)}
    tokenizer = FakeTokenizer(initial, continuation)
    grammar = ActionGrammar(tokenizer, 2)
    assert grammar(0, [0, 10]) == [1, 11, 20, 22, 23]
    assert grammar(0, [0, 10, 20]) == [1, 21]
    forbidden = ActionGrammar(tokenizer, 1, "up")
    assert forbidden(0, [0, 10]) == [11]
    assert forbidden(0, [0, 10, 11]) == [1]


def test_eos_and_finished_batch_padding():
    grammar = ActionGrammar(FakeTokenizer(), 1)
    assert 1 not in grammar(0, [0])
    assert 1 not in grammar(0, [0, 10])
    assert grammar(0, [0, 10, 11]) == [1]
    assert grammar(0, [0, 10, 11, 1]) == [0]
    assert grammar(0, [0, 10, 11, 1, 0, 0]) == [0]


@pytest.mark.parametrize("prefix, message", [
    ([], "decoder-start"),
    ([10], "decoder-start"),
    ([0, 0], "padding is illegal"),
    ([0, 1], "complete action"),
    ([0, 10, 1], "complete action"),
    ([0, 99], "illegal action token"),
    ([0, 10, 11, 20], "illegal action token"),
    ([0, 10, 11, 1, 10], "after EOS"),
    ([0, 10, 11, 1, 1], "after EOS"),
    ([[0]], "flat sequence"),
])
def test_illegal_decoder_states_fail_explicitly(prefix, message):
    with pytest.raises(ValueError, match=message):
        ActionGrammar(FakeTokenizer(), 1)(0, prefix)


def test_tensor_like_prefix_and_batch_id_do_not_change_constraints():
    class TensorLike:
        def tolist(self):
            return [0, 10]

    grammar = ActionGrammar(FakeTokenizer(), 2)
    assert grammar(7, TensorLike()) == grammar(0, [0, 10]) == [11, 12]


@pytest.mark.parametrize("maximum", [0, -1, True, 2.5])
def test_invalid_limits(maximum):
    with pytest.raises(ValueError, match="positive integer"):
        ActionGrammar(FakeTokenizer(), maximum)


def test_invalid_forbidden_action():
    with pytest.raises(ValueError, match="forbidden_first"):
        ActionGrammar(FakeTokenizer(), 2, "jump")


def test_rejects_context_dependent_tokenization():
    class ContextualTokenizer(FakeTokenizer):
        def encode(self, text, add_special_tokens=False):
            tokens = super().encode(text, add_special_tokens)
            if len(text.split()) > 2:
                tokens[-1] = 99
            return tokens

    with pytest.raises(ValueError, match="beyond two words"):
        ActionGrammar(ContextualTokenizer(), 3)


def test_rejects_unknown_tokens_and_indistinguishable_actions():
    unknown = FakeTokenizer()
    unknown.initial["up"] = (2,)
    with pytest.raises(ValueError, match="unknown"):
        ActionGrammar(unknown, 2)
    duplicate = FakeTokenizer()
    duplicate.initial["up"] = duplicate.initial["down"]
    with pytest.raises(ValueError, match="distinguish"):
        ActionGrammar(duplicate, 2)


def test_tiny_t5_generate_obeys_the_callback_without_downloads():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizer = FakeTokenizer()
    grammar = ActionGrammar(tokenizer, 2, "up")
    config = transformers.T5Config(
        vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1,
        num_decoder_layers=1, num_heads=2, dropout_rate=0.0,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = transformers.T5ForConditionalGeneration(config).eval()
        generated = model.generate(
            input_ids=torch.tensor([[3, 4], [4, 3]]),
            attention_mask=torch.ones((2, 2), dtype=torch.long),
            max_new_tokens=8, do_sample=False, num_beams=1,
            prefix_allowed_tokens_fn=grammar,
        ).tolist()
    valid_paths = {
        tuple([0, *tokenizer.encode(" ".join(words)), 1])
        for length in (1, 2)
        for words in product(ACTIONS, repeat=length)
        if words[0] != "up"
    }
    for sequence in generated:
        assert 1 in sequence
        end = sequence.index(1) + 1
        assert tuple(sequence[:end]) in valid_paths
        assert all(token == 0 for token in sequence[end:])
