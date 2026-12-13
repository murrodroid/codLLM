"""Reversible ICD10h target paths and token-level decoding constraints."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedTokenizerBase

CODEC_VERSION = 1
LEVEL_LENGTHS = (1, 3, 5, 7)
_CODE = re.compile(r"[A-Z](?:[0-9]{2}(?:\.[0-9](?:[0-9]{2})?)?)?")


def _path(code: str) -> tuple[str, ...]:
    return tuple(code[:length] for length in LEVEL_LENGTHS if length <= len(code))


@dataclass(eq=False)
class _Node:
    children: dict[int, _Node] = field(default_factory=dict)
    code: str | None = None
    followed_code: str | None = None
    distance: int = 0


def _insert(root: _Node, ids: tuple[int, ...], code: str, *, followed: bool = False) -> None:
    node = root
    for token in ids:
        node = node.children.setdefault(token, _Node())
    if not ids or (node.followed_code if followed else node.code) not in (None, code):
        raise ValueError(f"Ambiguous or empty tokenizer path for {code!r}")
    if followed:
        node.followed_code = code
    else:
        node.code = code


def _finish(node: _Node, continuation_cost: int) -> int:
    distances = [1 + _finish(child, continuation_cost) for child in node.children.values()]
    if node.followed_code:
        distances.append(continuation_cost)
    node.distance = 1 if node.code else min(distances)
    return node.distance


class LabelCodec:
    """Compile the reviewed inventory into initial-code and subsequent-code tries."""

    def __init__(
        self,
        mode: str,
        codes: Iterable[str],
        tokenizer: PreTrainedTokenizerBase,
        separator: str,
        weights: Sequence[float] | None = None,
    ) -> None:
        self.mode = mode
        self.codes = tuple(sorted(set(codes)))
        self.separator = separator
        if not self.codes or not separator:
            raise ValueError("A nonempty masterlist and label separator are required")
        invalid = [
            code
            for code in self.codes
            if not _CODE.fullmatch(code) or separator in code
        ]
        if invalid:
            raise ValueError(
                f"Unsupported masterlist code form or separator collision ({len(invalid)}): {invalid[:10]}"
            )
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        if self.eos_id is None or self.pad_id is None or self.eos_id == self.pad_id:
            raise ValueError("ICD10h decoding requires distinct EOS and padding tokens")
        self.weights = (
            tuple(float(w) for w in weights)
            if weights is not None
            else (1.0,) * len(LEVEL_LENGTHS)
        )
        if len(self.weights) != len(LEVEL_LENGTHS) or not all(
            math.isfinite(w) and w > 0 for w in self.weights
        ):
            raise ValueError("Expected four positive finite ICD10h depth weights")

        self.node_ids: dict[str, int] = {}
        self.sep_id: int | None = None
        self._token_weights: dict[int, float] = {}
        self._first = _Node()
        self._next = _Node()
        self._first_ids: dict[str, tuple[int, ...]] = {}
        self._next_ids: dict[str, tuple[int, ...]] = {}
        if mode == "hierarchy":
            nodes = sorted({node for code in self.codes for node in _path(code)})
            tokens = [f"<ICD:{node}>" for node in nodes] + ["<ICD:SEP>"]
            tokenizer.add_tokens(tokens)
            ids = [tokenizer.convert_tokens_to_ids(token) for token in tokens]
            if len(set(ids)) != len(ids) or set(ids) & {
                self.eos_id,
                self.pad_id,
                tokenizer.unk_token_id,
            }:
                raise ValueError("Hierarchy tokenizer IDs are ambiguous")
            self.node_ids = dict(zip(nodes, ids[:-1], strict=True))
            self.sep_id = ids[-1]
            for node, idx in self.node_ids.items():
                self._token_weights[idx] = self.weights[LEVEL_LENGTHS.index(len(node))]
            for code in self.codes:
                path = tuple(self.node_ids[node] for node in _path(code))
                self._first_ids[code] = path
                self._next_ids[code] = (self.sep_id, *path)
        elif mode == "legal_text":
            if weights is not None:
                raise ValueError("Depth weights require hierarchy mode")
            self._compile_text(tokenizer)
        else:
            raise ValueError(f"Unknown constrained decoder mode: {mode}")
        for code in self.codes:
            _insert(self._first, self._first_ids[code], code)
            _insert(self._next, self._next_ids[code], code)
        continuation_cost = min(map(len, self._next_ids.values())) + 1
        _finish(self._first, continuation_cost)
        _finish(self._next, continuation_cost)
        for root in (self._first, self._next):
            stack = [root]
            while stack:
                node = stack.pop()
                if self._boundary(node) and node.children.keys() & self._next.children.keys():
                    raise ValueError(
                        f"Ambiguous separator at code boundary {node.code!r}"
                    )
                stack.extend(node.children.values())

    def _compile_text(self, tokenizer: PreTrainedTokenizerBase) -> None:
        def encode(text: str) -> tuple[int, ...]:
            ids = tuple(tokenizer.encode(text, add_special_tokens=False))
            if not ids or set(ids) & {self.eos_id, self.pad_id, tokenizer.unk_token_id}:
                raise ValueError(f"Unrepresentable legal text {text!r}")
            return ids

        def verify(ids: tuple[int, ...], expected: list[str]) -> None:
            text = tokenizer.decode(
                list(ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if [part.strip() for part in text.split(self.separator)] != expected:
                raise ValueError(
                    f"Tokenizer failed legal-text round trip for {expected!r}: {text!r}"
                )

        anchor = self.codes[0]
        anchor_prefix = encode(anchor + self.separator)

        def after_anchor(text: str) -> tuple[int, ...]:
            ids = encode(anchor + self.separator + text)
            if ids[: len(anchor_prefix)] != anchor_prefix:
                raise ValueError(f"Tokenizer merges across the start of the next ICD10h code: {text!r}")
            return ids[len(anchor_prefix) :]

        anchor_tail = after_anchor(anchor)
        for code in self.codes:
            first = encode(code)
            next_code = after_anchor(code)
            first_followed = encode(code + self.separator)
            next_followed = after_anchor(code + self.separator)
            if first_followed + anchor_tail != encode(self.separator.join((code, anchor))):
                raise ValueError(f"Tokenizer has an unsupported ICD10h separator boundary after {code!r}")
            verify(first, [code])
            verify(anchor_prefix + next_code, [anchor, code])
            verify(anchor_prefix + next_followed + anchor_tail, [anchor, code, anchor])
            self._first_ids[code] = first
            self._next_ids[code] = next_code
            _insert(self._first, first_followed, code, followed=True)
            _insert(self._next, next_followed, code, followed=True)
        self._text_tokenizer = tokenizer

    def _boundary(self, node: _Node) -> str | None:
        """Return the completed code at a transition into the next code trie."""
        return node.followed_code if self.mode == "legal_text" else node.code

    def _moves(self, node: _Node) -> dict[int, _Node]:
        return node.children | self._next.children if self._boundary(node) else node.children

    def allowed(self, prefix: Sequence[int], remaining: int) -> list[int]:
        """Return actions that can still reach an endpoint and emit EOS within the budget."""
        node = self._first
        for token in prefix:
            token = int(token)
            if token in (self.eos_id, self.pad_id):
                return [self.pad_id]
            child = self._moves(node).get(token)
            if child is None:
                raise ValueError(f"Invalid ICD10h decoder prefix at token {token}")
            node = child
        choices = [
            token
            for token, child in self._moves(node).items()
            if child.distance < remaining
        ]
        if node.code and remaining >= 1:
            choices.append(self.eos_id)
        if not choices:
            raise ValueError(
                "Insufficient generation budget to finish a legal ICD10h code and EOS"
            )
        return choices

    def encode_targets(self, texts: Iterable[str], max_length: int) -> list[list[int]]:
        """Encode complete single- or multi-code targets, rejecting unknowns and truncation."""
        rows = [[code.strip() for code in text.split(self.separator)] for text in texts]
        unknown = Counter(
            code for row in rows for code in row if code not in self._first_ids
        )
        if unknown:
            raise ValueError(
                f"Gold labels absent from ICD10h inventory ({sum(unknown.values())}): {unknown.most_common(10)}"
            )
        targets = []
        for row in rows:
            if self.mode == "legal_text":
                ids = self._text_tokenizer.encode(self.separator.join(row), add_special_tokens=False)
            else:
                ids = list(self._first_ids[row[0]])
                for code in row[1:]:
                    ids.extend(self._next_ids[code])
            ids.append(self.eos_id)
            if len(ids) > max_length:
                raise ValueError(
                    f"ICD10h target needs {len(ids)} tokens including EOS, budget is {max_length}"
                )
            targets.append(ids)
        return targets

    def decode_batch(self, sequences: Iterable[Sequence[int]]) -> list[str]:
        """Recover canonical label strings from complete targets or generated sequences."""
        rows = []
        for sequence in sequences:
            node = self._first
            codes = []
            ended = False
            for raw in sequence:
                token = int(raw)
                if token in (self.pad_id, -100):
                    continue
                if ended:
                    raise ValueError("Unexpected token after ICD10h EOS")
                if token == self.eos_id:
                    if not node.code:
                        raise ValueError("EOS before an assignable ICD10h endpoint")
                    codes.append(node.code)
                    ended = True
                    continue
                if (boundary := self._boundary(node)) and token in self._next.children:
                    codes.append(boundary)
                    node = self._next
                if token not in node.children:
                    raise ValueError(f"Invalid ICD10h decoder token {token}")
                node = node.children[token]
            if not ended:
                raise ValueError("ICD10h sequence ended without EOS")
            rows.append(self.separator.join(codes))
        return rows

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute weighted teacher-forced cross entropy over branching grammar decisions."""
        if self.mode != "hierarchy":
            raise ValueError("Masked ICD10h training requires hierarchy mode")
        decisions: list[tuple[int, ...]] = []
        batches: list[int] = []
        times: list[int] = []
        targets: list[int] = []
        weights: list[float] = []
        for batch, row in enumerate(labels.detach().tolist()):
            node = self._first
            ended = False
            for pos, token in enumerate(row):
                if token in (-100, self.pad_id):
                    continue
                choices = self._moves(node)
                if ended or (
                    token not in choices and not (node.code and token == self.eos_id)
                ):
                    raise ValueError(
                        f"Illegal teacher-forced ICD10h target token {token}"
                    )
                if len(choices) + bool(node.code) > 1:
                    legal = (*choices, self.eos_id) if node.code else tuple(choices)
                    decisions.append(legal)
                    batches.append(batch)
                    times.append(pos)
                    targets.append(legal.index(token))
                    weights.append(self._token_weights.get(token, 1.0))
                if token == self.eos_id:
                    ended = True
                else:
                    node = choices[token]
            if node is not self._first and not ended:
                raise ValueError("Missing EOS in ICD10h training target")
        if not decisions:
            return logits.reshape(-1)[:0].sum().float()
        width = max(map(len, decisions))
        ids = torch.tensor(
            [row + (-1,) * (width - len(row)) for row in decisions],
            device=logits.device,
        )
        selected = (
            logits[
                torch.tensor(batches, device=logits.device)[:, None],
                torch.tensor(times, device=logits.device)[:, None],
                ids,
            ]
            .float()
            .masked_fill(ids < 0, -torch.inf)
        )
        losses = torch.nn.functional.cross_entropy(
            selected, torch.tensor(targets, device=logits.device), reduction="none"
        )
        return (losses * losses.new_tensor(weights)).sum() / sum(weights)


def build_codec(
    mode: str,
    codes: Iterable[str],
    tokenizer: PreTrainedTokenizerBase,
    separator: str,
    weights: Sequence[float] | None = None,
) -> LabelCodec:
    """Construct a deterministic codec, extending the tokenizer only in hierarchy mode."""
    return LabelCodec(mode, codes, tokenizer, separator, weights)
