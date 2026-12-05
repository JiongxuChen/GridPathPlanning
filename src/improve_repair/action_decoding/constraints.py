"""Token constraints for space-separated repair actions, without map access.

The first action and subsequent actions have separate token tries: a tokenizer
may encode a word differently at the beginning of a string.  Trie traversal is
nondeterministic at word boundaries so that shared token prefixes never cause
one direction to be excluded merely because another direction is forbidden.
"""

from dataclasses import dataclass, field
from itertools import product
from operator import index


ACTIONS = ("up", "down", "left", "right")


@dataclass
class _Node:
    children: dict[int, int] = field(default_factory=dict)
    terminal: bool = False


def _trie(spellings: dict[str, tuple[int, ...]]) -> list[_Node]:
    nodes = [_Node()]
    for spelling in spellings.values():
        node = 0
        for token in spelling:
            if token not in nodes[node].children:
                nodes[node].children[token] = len(nodes)
                nodes.append(_Node())
            node = nodes[node].children[token]
        nodes[node].terminal = True
    return nodes


class ActionGrammar:
    """A Hugging Face ``prefix_allowed_tokens_fn`` for T5 repair generation.

    Accepts one to ``max_actions`` complete actions, separated by spaces, then
    EOS. ``forbidden_first`` excludes one *complete first action* only. Later
    occurrences of that direction remain permitted. No grid, execution result,
    or path-validity information is consulted.

    Decoder prefixes must begin with T5's decoder-start/pad token. EOS is legal
    only at a complete action boundary. After EOS, only padding is accepted and
    returned, supporting finished rows in a batched ``generate`` call.

    Tokenizers must preserve action spellings under space-separated
    concatenation. Initial and continuation spellings may differ; all pairs
    and triples are checked at construction. Unsupported contextual encodings
    are rejected rather than silently imposing an incorrect grammar.
    """

    def __init__(self, tokenizer, max_actions: int, forbidden_first: str | None = None):
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if forbidden_first is not None and forbidden_first not in ACTIONS:
            raise ValueError(f"forbidden_first must be one of {ACTIONS}, or None")
        self.max_actions = max_actions
        self.forbidden_first = forbidden_first
        try:
            self.pad_token_id = index(tokenizer.pad_token_id)
            self.eos_token_id = index(tokenizer.eos_token_id)
        except (AttributeError, TypeError) as exc:
            raise ValueError("tokenizer must define integer pad_token_id and eos_token_id") from exc
        if self.pad_token_id < 0 or self.eos_token_id < 0 or self.pad_token_id == self.eos_token_id:
            raise ValueError("T5 pad and EOS must be distinct non-negative token IDs")

        special_ids = {self.pad_token_id, self.eos_token_id}
        special_ids.update(getattr(tokenizer, "all_special_ids", None) or [])
        unknown = getattr(tokenizer, "unk_token_id", None)
        if unknown is not None:
            special_ids.add(unknown)

        def encode(text: str) -> tuple[int, ...]:
            try:
                tokens = tuple(index(token) for token in tokenizer.encode(text, add_special_tokens=False))
            except (AttributeError, TypeError) as exc:
                raise ValueError("tokenizer.encode must return a flat sequence of integer token IDs") from exc
            if not tokens or any(token < 0 or token in special_ids for token in tokens):
                raise ValueError(f"action text {text!r} has an empty, unknown, or special-token encoding")
            return tokens

        initial = {action: encode(action) for action in ACTIONS}
        continuation: dict[str, tuple[int, ...]] = {}
        for first, second in product(ACTIONS, repeat=2):
            combined = encode(f"{first} {second}")
            prefix = initial[first]
            suffix = combined[len(prefix):]
            if combined[:len(prefix)] != prefix or not suffix:
                raise ValueError("tokenizer cannot compose space-separated actions: a following word changes the prefix")
            if second in continuation and continuation[second] != suffix:
                raise ValueError("tokenizer cannot compose space-separated actions: continuation depends on the previous word")
            continuation[second] = suffix
        for first, second, third in product(ACTIONS, repeat=3):
            expected = initial[first] + continuation[second] + continuation[third]
            if encode(f"{first} {second} {third}") != expected:
                raise ValueError("tokenizer cannot compose space-separated actions beyond two words")
        for spellings in (initial, continuation):
            if len(set(spellings.values())) != len(ACTIONS):
                raise ValueError("tokenizer must distinguish all four action words")

        self._tries = (
            _trie({action: tokens for action, tokens in initial.items() if action != forbidden_first}),
            _trie(continuation),
        )

    def __call__(self, batch_id: int, input_ids) -> list[int]:
        """Return sorted legal next-token IDs for one decoder prefix."""
        del batch_id  # Every row uses the same grammar; no per-example state.
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        try:
            tokens = [index(token) for token in input_ids]
        except TypeError as exc:
            raise ValueError("decoder input_ids must be a flat sequence of integer token IDs") from exc
        if not tokens or tokens[0] != self.pad_token_id:
            raise ValueError("T5 decoder prefix must begin with exactly one decoder-start/pad token")

        # (trie kind, number of previously completed actions, current trie node)
        states = {(0, 0, 0)}
        ended = False
        for position, token in enumerate(tokens[1:], start=1):
            if ended:
                if token != self.pad_token_id:
                    raise ValueError(f"only padding is legal after EOS (decoder position {position})")
                continue
            if token == self.eos_token_id:
                if not any(self._tries[kind][node].terminal for kind, _, node in states):
                    raise ValueError(f"EOS requires at least one complete action (decoder position {position})")
                ended = True
                continue
            if token == self.pad_token_id:
                raise ValueError(f"padding is illegal before EOS (decoder position {position})")

            following = set()
            for kind, completed, node in states:
                child = self._tries[kind][node].children.get(token)
                if child is None:
                    continue
                following.add((kind, completed, child))
                if self._tries[kind][child].terminal and completed + 1 < self.max_actions:
                    following.add((1, completed + 1, 0))
            if not following:
                raise ValueError(f"illegal action token {token} at decoder position {position}")
            states = following

        if ended:
            return [self.pad_token_id]
        allowed = set()
        for kind, _, node in states:
            allowed.update(self._tries[kind][node].children)
            if self._tries[kind][node].terminal:
                allowed.add(self.eos_token_id)
        if not allowed:
            raise ValueError("decoder prefix has no legal action continuation")
        return sorted(allowed)
