"""Frozen Frontier hierarchy search. All candidates are generated without reference labels."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from codllm.labels.hierarchy import LabelCodec

PathCodes = tuple[str, ...]
CodeSet = frozenset[str]
WIDTH = 4


@dataclass
class SearchResult:
    """Keep ordered paths for auditing and ranked distinct sets for downstream scoring."""

    greedy: PathCodes
    beams: list[PathCodes]
    scores: dict[PathCodes, float]
    expanded: list[PathCodes]

    def rank(self, *, expand: bool, marginalize: bool) -> list[CodeSet]:
        """Rank the same candidates by best path or summed two-code probability."""
        values: dict[CodeSet, float] = {}
        paths = self.expanded if expand else self.beams
        for path in paths:
            key = frozenset(path)
            if key in values:
                continue
            if len(key) == 2:
                pair = tuple(sorted(key))
                high, low = sorted((self.scores[pair], self.scores[pair[::-1]]), reverse=True)
                values[key] = high + math.log1p(math.exp(low - high)) if marginalize else high
            else:
                values[key] = max(self.scores[p] for p in paths if frozenset(p) == key)
        return sorted(values, key=values.get, reverse=True)

    def candidates(self) -> dict[str, list[CodeSet]]:
        """Separate native beam ordering, rescoring, order summation and count expansion."""
        return {
            "greedy_replay": [frozenset(self.greedy)],
            "a1": list(dict.fromkeys(map(frozenset, self.beams))),
            "pair_max": self.rank(expand=False, marginalize=False),
            "a2": self.rank(expand=False, marginalize=True),
            "a3": self.rank(expand=True, marginalize=True),
        }


def score_paths(model: Any, inputs: dict[str, torch.Tensor], paths: list[PathCodes], budget: int) -> list[float]:
    """Sum FP32 legal log probabilities, including separator and EOS, under each path's own history."""
    codec = model.icd10h_codec
    targets = codec.encode_targets((codec.separator.join(path) for path in paths), budget)
    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in targets], batch_first=True, padding_value=-100
    ).to(inputs["input_ids"].device)
    decoder = model.prepare_decoder_input_ids_from_labels(labels=labels)
    logits = model(**inputs, decoder_input_ids=decoder, use_cache=False).logits
    # Put the chosen action first so a single masked log-softmax handles every sibling count.
    choices, rows, steps = [], [], []
    for row, tokens in enumerate(targets):
        for pos, token in enumerate(tokens):
            allowed = codec.allowed(tokens[:pos], budget - pos)
            allowed.remove(token)
            if allowed:
                rows.append(row)
                steps.append(pos)
                choices.append([token, *allowed])
    if not choices:
        return [0.0] * len(paths)
    width = max(map(len, choices))
    ids = torch.tensor([c + [-1] * (width - len(c)) for c in choices], device=logits.device)
    batch = torch.tensor(rows, device=logits.device)
    time = torch.tensor(steps, device=logits.device)
    values = logits[batch[:, None], time[:, None], ids].float().masked_fill(ids < 0, -torch.inf)
    logp = values.log_softmax(-1)[:, 0]
    totals = logits.new_zeros(labels.shape, dtype=torch.float32)
    totals[batch, time] = logp
    if not torch.isfinite(totals).all():
        raise ValueError("Non-finite legal path score.")
    return totals.sum(1).tolist()


def _decode(codec: LabelCodec, ids: torch.Tensor) -> list[PathCodes]:
    """Preserve order and repeats until set ranking."""
    sequences = ids.tolist()
    # Transformers 5.13 pads finished beams with EOS when the pad ID is zero.
    for seq in sequences:
        while len(seq) > 1 and seq[-2:] == [codec.eos_id, codec.eos_id]:
            seq.pop()
    return [tuple(text.split(codec.separator)) for text in codec.decode_batch(sequences)]


def _take(inputs: dict[str, torch.Tensor], rows: Iterable[int]) -> dict[str, torch.Tensor]:
    """Select the encoder input associated with every candidate in a minibatch."""
    index = torch.tensor(list(rows), device=inputs["input_ids"].device)
    return {key: value.index_select(0, index) for key, value in inputs.items()}


def expand_counts(
    model: Any, inputs: dict[str, torch.Tensor], beams: list[list[PathCodes]], budget: int
) -> list[list[PathCodes]]:
    """Retain every earlier stop and one greedy extra code after each complete beam.

    Frontier has exactly four actions per code. The five-token generation cap forces
    termination after the extra code only for proposing paths, never for scoring them.
    """
    codec = model.icd10h_codec
    if codec.mode != "hierarchy" or any(len(code) != 7 for code in codec.codes):
        raise ValueError("Count expansion requires the four-level Frontier hierarchy.")
    expanded = [list(dict.fromkeys(paths)) for paths in beams]
    extensions = defaultdict(list)
    for row, paths in enumerate(beams):
        for path in dict.fromkeys(paths):
            expanded[row].extend(path[:n] for n in range(1, len(path)))
            if 5 * (len(path) + 1) <= budget:
                extensions[len(path)].append((row, path))
    for group in extensions.values():
        prefixes = codec.encode_targets((codec.separator.join(path) for _, path in group), budget)
        decoder_ids = torch.tensor(
            [[codec.pad_id, *tokens[:-1], codec.sep_id] for tokens in prefixes], device=inputs["input_ids"].device
        )
        generated = model.generate(
            **_take(inputs, (row for row, _ in group)),
            decoder_input_ids=decoder_ids,
            num_beams=1,
            do_sample=False,
            max_new_tokens=5,
        )
        for (row, path), extended in zip(group, _decode(codec, generated), strict=True):
            if extended[:-1] != path:
                raise ValueError("Unexpected continuation at a code boundary.")
            expanded[row].append(extended)
    return [list(dict.fromkeys(paths)) for paths in expanded]


@torch.inference_mode()
def search(model: Any, inputs: dict[str, torch.Tensor], budget: int) -> list[SearchResult]:
    """Generate greedy and four ordered beams, then share teacher-forced scores across all experiments."""
    codec = model.icd10h_codec
    greedy = _decode(codec, model.generate(**inputs, num_beams=1, do_sample=False, max_new_tokens=budget))
    generated = model.generate(
        **inputs,
        num_beams=WIDTH,
        num_return_sequences=WIDTH,
        max_new_tokens=budget,
        length_penalty=0.0,
        early_stopping="never",
        do_sample=False,
    )
    paths = _decode(codec, generated)
    beams = [paths[i : i + WIDTH] for i in range(0, len(paths), WIDTH)]
    expanded = expand_counts(model, inputs, beams, budget)
    jobs = []
    for row, candidates in enumerate(expanded):
        required = dict.fromkeys(candidates)
        for path in candidates:
            if len(set(path)) == 2:
                pair = tuple(sorted(set(path)))
                required[pair] = required[pair[::-1]] = None
        jobs.extend((row, path) for path in required)
    scores = [{} for _ in greedy]
    for start in range(0, len(jobs), 128):
        chunk = jobs[start : start + 128]
        batch = _take(inputs, (row for row, _ in chunk))
        values = score_paths(model, batch, [path for _, path in chunk], budget)
        for (row, path), score in zip(chunk, values, strict=True):
            scores[row][path] = score
    return [SearchResult(*args) for args in zip(greedy, beams, scores, expanded, strict=True)]
