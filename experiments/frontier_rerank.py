"""Reference-free candidate expansion and grouped, out-of-fold exact-set ranking."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.frontier_search import CodeSet, SearchResult


def proposals(
    result: SearchResult, ordinary: CodeSet, neighbors: tuple, frequencies: Counter, code_counts: Counter,
) -> dict:
    """Preserve A3 order, then append distinct ordinary and top-four training-history proposals."""
    similarity, _, votes, code_votes = neighbors
    base = result.rank(expand=True, marginalize=True)
    extra = [ordinary, *(key for key, _ in votes.most_common(4))]
    pool = list(dict.fromkeys([*base, *(p for p in extra if p)]))
    features = []
    scores = []
    for candidate in pool:
        if candidate not in base:
            scores.append(None)
        elif len(candidate) == 2:
            pair = tuple(sorted(candidate))
            scores.append(float(np.logaddexp(result.scores[pair], result.scores[pair[::-1]])))
        else:
            scores.append(max(result.scores[p] for p in result.expanded if frozenset(p) == candidate))
        features.append([
            len(candidate), len(ordinary), int(ordinary == candidate), len(candidate & ordinary),
            int(candidate == base[0]), base.index(candidate) + 1 if candidate in base else 0,
            len(candidate & base[0]), similarity, votes[candidate], min(code_votes[c] for c in candidate),
            max((v for c, v in code_votes.items() if c not in candidate), default=0),
            math.log1p(frequencies[candidate]), math.log1p(min(code_counts[c] for c in candidate)),
        ])
    return dict(
        pool=list(map(sorted, pool)), base=len(base), hierarchy=scores, features=features, ordinary=sorted(ordinary)
    )


def orders(candidate: list[str]) -> list[tuple[str, ...]]:
    """Score both orders for pairs and the canonical order otherwise."""
    path = tuple(sorted(candidate))
    return [path, path[::-1]] if len(path) == 2 else [path]


def fold_ids(groups: np.ndarray, count: int = 5) -> np.ndarray:
    """Shuffle whole connected components independent of code frequencies or labels."""
    identities, index = np.unique(groups, return_inverse=True)
    if len(identities) < count or count < 2:
        raise ValueError("Insufficient independent groups.")
    return (np.random.default_rng(777).permutation(len(identities)) % count)[index]


def hierarchy_choice(request: dict) -> CodeSet:
    """Apply unchanged A3 scoring to the expanded pool. Ties favor the original candidate."""
    scores = [s if s is not None else -np.inf for s in request["hierarchy"]]
    return frozenset(request["pool"][int(np.argmax(scores))])


def candidate_matrix(request: dict, expand: bool) -> np.ndarray:
    """Include absolute and relative likelihood, ordinary agreement, rank and history support."""
    n = len(request["pool"]) if expand else request["base"]
    scores = request["hierarchy"][:n]
    first = scores[0]
    confidence = request["confidence"]
    margin = first - scores[1] if request["base"] > 1 else np.nan
    rows = []
    for score, evidence in zip(scores, request["features"][:n], strict=True):
        logp = score if score is not None else np.nan
        rows.append([*evidence, logp, logp - first, first, margin, confidence])
    return np.asarray(rows, dtype=float)


def crossfit(
    requests: list[dict], indices: np.ndarray, labels: list[CodeSet], weights: np.ndarray, folds: np.ndarray,
    *, expand: bool, external: list[dict] | None = None, normalize_pool: bool = False,
) -> tuple[list[CodeSet], np.ndarray]:
    """Fit only on other folds, weighting each description equally and retaining conflicting targets."""
    matrices = [candidate_matrix(r, expand) for r in requests]
    offsets = np.cumsum([0, *map(len, matrices)])
    features = np.concatenate(matrices)
    request_folds = np.full(len(requests), -1)
    request_folds[indices] = folds
    if (request_folds < 0).any() or not np.array_equal(request_folds[indices], folds):
        raise ValueError("A model input crossed folds or was never scored.")
    pools = [list(map(frozenset, r["pool"][:len(m)])) for r, m in zip(requests, matrices, strict=True)]
    # Compress repeated rows into one weighted positive and/or negative per candidate.
    total = np.bincount(indices, weights=weights)
    positive = np.zeros(len(features))
    for i, y, w in zip(indices, labels, weights, strict=True):
        if y in pools[i]:
            positive[offsets[i] + pools[i].index(y)] += w
    sizes = np.diff(offsets)
    negative = np.repeat(total, sizes) - positive
    candidate_folds = np.repeat(request_folds, sizes)
    if external is not None:
        matrices = [candidate_matrix(r, expand) for r in external]
        offsets = np.cumsum([0, *map(len, matrices)])
        pools = [list(map(frozenset, r["pool"][:len(m)])) for r, m in zip(external, matrices, strict=True)]
        indices = np.arange(len(external))
    scoring = np.concatenate(matrices)
    predictions = np.full(len(scoring), np.nan)
    for fold in (np.unique(folds) if external is None else [-1]):
        held = candidate_folds == fold
        pos = np.flatnonzero(~held & (positive > 0))
        neg = np.flatnonzero(~held & (negative > 1e-12))
        if not len(pos) or not len(neg):
            raise ValueError("Insufficient fit support.")
        model = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.07, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=777,
        )
        model.fit(
            features[np.r_[pos, neg]], np.r_[np.ones(len(pos)), np.zeros(len(neg))],
            sample_weight=np.r_[positive[pos], negative[neg]],
        )
        evaluate = held if external is None else np.ones(len(scoring), dtype=bool)
        predictions[evaluate] = model.predict_proba(scoring[evaluate])[:, 1]
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete out-of-fold predictions.")
    if normalize_pool:
        mass = np.add.reduceat(predictions, offsets[:-1])
        if (mass <= 0).any():
            raise ValueError("Conditional candidate scores need positive mass.")
        predictions /= np.repeat(mass, np.diff(offsets))
    output = [pool[int(np.argmax(predictions[offsets[i]:offsets[i+1]]))] for i, pool in enumerate(pools)]
    return [output[i] for i in indices], np.maximum.reduceat(predictions, offsets[:-1])[indices]
