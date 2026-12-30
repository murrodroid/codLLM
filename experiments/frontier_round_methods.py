"""Fixed-budget Frontier experiments. Larger scores always mean greater confidence."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor

from experiments.frontier_rerank import CodeSet
from experiments.publication_council import matrix, review

BUDGETS = (5, 10, 20)


def hierarchy_features(request: dict, emitted: CodeSet) -> list[float]:
    """Describe A3 support for the actual ordinary emission, excluding all B3 proposals."""
    n = request["base"]
    pool = list(map(frozenset, request["pool"][:n]))
    scores = np.asarray(request["hierarchy"][:n], dtype=float)
    rank = pool.index(emitted) if emitted in pool else -1
    top = pool[0]
    return [
        n, len(top), scores[0], scores[0] - scores[1] if n > 1 else np.nan,
        np.logaddexp.reduce(scores), float(top == emitted), len(top & emitted), len(top ^ emitted),
        rank + 1, scores[rank] if rank >= 0 else np.nan,
    ]


def in_pool(requests: list[dict], indices: np.ndarray, labels: list[CodeSet]) -> np.ndarray:
    """Identify eligible conditional training examples or count test misses after prediction."""
    pools = [set(map(frozenset, r["pool"][:r["base"]])) for r in requests]
    return np.array([y in pools[i] for i, y in zip(indices, labels, strict=True)])


def direct(x: np.ndarray, y: np.ndarray, weights: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fit the same direct classifier in all arms at a constant total sample weight."""
    model = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.07, max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=False, random_state=777,
    )
    model.fit(x, y, sample_weight=weights / weights.mean())
    return model.predict_proba(target)[:, 1]


def paired_rank(
    x: np.ndarray, errors: np.ndarray, target: np.ndarray, *, rounds: int = 80, focused: bool = True,
) -> np.ndarray:
    """Boost logistic pair loss using Newton trees on validation rows, then return negative risk."""
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("C6 expects finite ordinary features.")
    positive, negative = np.flatnonzero(errors), np.flatnonzero(~errors)
    if not len(positive) or not len(negative):
        raise ValueError("Pair ranking needs errors and correct predictions.")
    rng = np.random.default_rng(777)
    unique, index = np.unique(x, axis=0, return_inverse=True)
    risk = np.zeros(len(unique))
    prediction = np.zeros(len(target))
    for iteration in range(rounds):
        a = rng.choice(positive, size=2 * len(x))
        b = rng.choice(negative, size=len(a))
        weight = np.ones(len(a))
        if focused and iteration:
            # Average ranks keep identical descriptions together, independent of manifest order.
            ranks = rankdata(-risk[index]) * 100 / len(x)
            for cutoff in BUDGETS:
                weight += (ranks[a] <= cutoff) != (ranks[b] <= cutoff)
            weight += ranks[a] > max(BUDGETS)
        i, j = index[a], index[b]
        p = expit(risk[j] - risk[i])
        grad = np.bincount(np.r_[i, j], np.r_[weight * p, -weight * p], minlength=len(unique))
        curvature = weight * p * (1 - p)
        hess = np.bincount(np.r_[i, j], np.r_[curvature, curvature], minlength=len(unique))
        tree = DecisionTreeRegressor(max_leaf_nodes=15, min_samples_leaf=10, random_state=777)
        tree.fit(unique, grad / (hess + 1), sample_weight=hess + 1)
        risk += 0.07 * tree.predict(unique)
        prediction += 0.07 * tree.predict(target)
    return -prediction


def blends(scores: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Average midranks with fixed equal weights. C1 variants are mutually exclusive controls."""
    arms = ("C1a", "C1b", "C1c", "C1d", "C4", "C6")
    ranks = {k: rankdata(scores[k]) for k in arms}
    result = {}
    for size in (2, 3):
        for names in combinations(arms, size):
            if sum(n.startswith("C1") for n in names) <= 1:
                result["+".join(names)] = np.mean([ranks[k] for k in names], axis=0)
    return result


def group_queues(order: np.ndarray, groups: np.ndarray, errors: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Charge each review once. Adaptive expansion uses only outcomes from its paid first pass."""
    first = np.sort(np.unique(groups[order], return_index=True)[1])
    queues = {}
    for name, count in (("distinct", k), ("adaptive", k // 2)):
        seed = order[first[:count]]
        flags = np.zeros(len(groups), dtype=bool)
        flags[seed] = True
        rest = order[~flags[order]]
        if name == "adaptive":
            escalate = np.isin(groups[rest], groups[seed[errors[seed]]])
            rest = np.r_[rest[escalate], rest[~escalate]]
        flags[rest[:k - len(seed)]] = True
        queues[name] = flags
    return queues


def sensitivity(scores: dict[str, np.ndarray], errors: np.ndarray, groups: np.ndarray, draws: int = 50) -> dict:
    """Rebuild queues after omitting common descriptions and perturb adaptive seed ties separately."""
    sizes = np.bincount(groups)
    removed = np.argsort(-sizes, kind="stable")[:10]
    deltas = {}
    for method, confidence in scores.items():
        order = np.argsort(-confidence, kind="stable")[::-1]
        results = {str(p): [] for p in BUDGETS}
        for g in removed:
            kept = order[groups[order] != g]
            counts = np.cumsum(errors[kept])
            for pct in BUDGETS:
                k = len(kept) - max(1, (100 - pct) * len(kept) // 100)
                results[str(pct)].append(int(counts[k - 1]))
        deltas[method] = results
    bounds = {}
    for name, result in deltas.items():
        bounds[name] = {}
        for pct, values in result.items():
            diff = np.subtract(values, deltas["B2"][pct])
            bounds[name][pct] = [int(diff.min()), int(diff.max())]
    adaptive = {}
    for name, confidence in scores.items():
        if not (name.startswith("C") or name == "B2"):
            continue
        samples = {str(p): [] for p in BUDGETS}
        rng = np.random.default_rng(777)
        for _ in range(draws):
            shuffled = rng.permutation(len(errors))
            order = shuffled[np.argsort(confidence[shuffled], kind="stable")]
            for pct in BUDGETS:
                k = len(errors) - max(1, (100 - pct) * len(errors) // 100)
                flags = group_queues(order, groups, errors, k)["adaptive"]
                samples[str(pct)].append(int(errors[flags].sum()))
        adaptive[name] = {p: [min(a), float(np.median(a)), max(a)] for p, a in samples.items()}
    return dict(omit_one_delta_vs_b2=bounds, adaptive_tie_draws=draws, adaptive_tie_range=adaptive)


def evaluate(
    scores: dict[str, np.ndarray], errors: np.ndarray, groups: np.ndarray, single: np.ndarray,
) -> dict:
    """Compare each queue to B2 on the same coder, including discordant errors and tie sensitivity."""
    once = np.bincount(groups)[groups] == 1
    baseline = {p: review(scores["B2"], errors, p)[0] for p in BUDGETS}
    results = {}
    for method, confidence in scores.items():
        order = np.argsort(-confidence, kind="stable")[::-1]
        previous = {}
        for pct in BUDGETS:
            row, metrics = review(confidence, errors, pct)
            k = metrics["reviewed"]
            policies = {"row": row, **group_queues(order, groups, errors, k)}
            for policy, flags in policies.items():
                if flags.sum() != k:
                    raise ValueError("Review budget mismatch.")
                caught = flags & errors
                stats = matrix(flags, errors)
                stats.update(
                    capture=stats["tp"] / int(errors.sum()), precision=stats["tp"] / k,
                    gained=int((caught & ~baseline[pct]).sum()), lost=int((~flags & errors & baseline[pct]).sum()),
                    single=int((caught & single).sum()), single_once=int((caught & single & once).sum()),
                    distinct_errors=int(np.unique(groups[caught]).size),
                    descriptions=int(np.unique(groups[flags]).size),
                )
                if policy == "row":
                    stats["random_tie_caught"] = metrics["random_tie_caught"]
                prior = previous.get(policy, np.zeros_like(flags))
                if not (prior & ~flags).any():
                    stats["additional_precision"] = float(errors[flags & ~prior].mean())
                previous[policy] = flags
                results.setdefault(method, {}).setdefault(policy, {})[str(pct)] = stats
    return results
