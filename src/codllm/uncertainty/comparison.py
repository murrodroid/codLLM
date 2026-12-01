"""Compare matched correctness scores in frozen manifest order at the original-record level."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix

from codllm.evaluation.bootstrap import Config as BootstrapConfig
from codllm.evaluation.bootstrap import intervals
from codllm.uncertainty.correctness import atc_cutoff, review_cutoff


def _vector(values: ArrayLike, name: str, length: int | None = None) -> np.ndarray:
    """Require a nonempty one-dimensional vector aligned to its original records."""
    data = np.asarray(values)
    if data.ndim != 1 or not len(data) or (length is not None and len(data) != length):
        raise ValueError(
            f"{name} must be a nonempty aligned vector (expected length {length})."
        )
    return data


def _binary(values: ArrayLike, name: str, length: int | None = None) -> np.ndarray:
    """Reject missing targets and nonbinary slice membership."""
    data = _vector(values, name, length)
    if pd.isna(data).any() or not np.isin(data, [0, 1]).all():
        raise ValueError(f"{name} requires binary values.")
    return data.astype(bool, copy=False)


def _scores(values: ArrayLike, name: str, length: int | None = None) -> np.ndarray:
    """Read finite scores, including the decoder's finite empty-output sentinel."""
    data = _vector(values, name, length).astype(float, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} requires finite scores.")
    return data


def _ratio(numerator: float, denominator: float) -> float | None:
    """Return a JSON null when a rate has an empty denominator."""
    return float(numerator / denominator) if denominator else None


def _rates(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Carry undefined draw statistics until their null intervals are serialized."""
    return np.divide(
        numerator,
        denominator,
        where=denominator > 0,
        out=np.full(denominator.shape, np.nan),
    )


def _queue(
    review: np.ndarray,
    wrong: np.ndarray,
    slices: dict[str, np.ndarray],
    random_review: np.ndarray | None = None,
) -> dict[str, Any]:
    """Count accepted and reviewed outcomes, intersecting slices with the global decision."""
    reviewed = int(review.sum())
    errors = int(wrong.sum())
    caught = int(np.count_nonzero(review & wrong))
    accepted = len(wrong) - reviewed
    result = {
        "reviewed_rows": reviewed,
        "reviewed_errors": caught,
        "review_fraction": reviewed / len(wrong),
        "error_capture": _ratio(caught, errors),
        "accepted_rows": accepted,
        "accepted_coverage": accepted / len(wrong),
        "accepted_accuracy": _ratio(accepted - (errors - caught), accepted),
        "accepted_error_rate": _ratio(errors - caught, accepted),
        "slices": {},
    }
    for name, mask in slices.items():
        slice_errors = wrong & mask
        slice_caught = int(np.count_nonzero(review & slice_errors))
        total_errors = int(slice_errors.sum())
        result["slices"][name] = {
            "rows": int(mask.sum()),
            "errors": total_errors,
            "reviewed_rows": int(np.count_nonzero(mask & review)),
            "reviewed_errors": slice_caught,
            "error_capture": _ratio(slice_caught, total_errors),
        }
        if random_review is not None:
            result["slices"][name]["random_tie_error_capture"] = _ratio(
                random_review[slice_errors].sum(), total_errors
            )
    return result


def _atc(
    calibration: np.ndarray, correct: np.ndarray, confidence: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Match calibration accuracy with whole tied scores, favoring fewer accepts when equally close."""
    threshold = atc_cutoff(calibration, correct)
    accepted = confidence >= threshold
    return {
        "atc_threshold": threshold if np.isfinite(threshold) else None,
        "atc_comparison": ">=",
        "atc_calibration_accepted_fraction": float((calibration >= threshold).mean()),
        "atc_accuracy": float(accepted.mean()),
    }, accepted


def _capture_curve(
    ranked: np.ndarray, wrong: np.ndarray, slots: list[int]
) -> list[dict]:
    """Evaluate every budget from one stable cumulative error count and the two ends of its tie."""
    cumulative = np.r_[0, np.cumsum(wrong)]
    curve = []
    for pct, k in enumerate(slots):
        boundary = ranked[max(0, k - 1)]
        left, right = (
            np.searchsorted(ranked, boundary),
            np.searchsorted(ranked, boundary, side="right"),
        )
        share = (k - left) / (right - left)
        expected = cumulative[left] + share * (cumulative[right] - cumulative[left])
        curve.append(
            {
                "review_percent": pct,
                "reviewed_rows": k,
                "review_fraction": k / len(wrong),
                "error_capture": _ratio(cumulative[k], cumulative[-1]),
                "random_tie_error_capture": _ratio(expected, cumulative[-1]),
                "boundary_tie_rows": int(right - left) if k else 0,
                "boundary_tie_reviewed_rows": int(k - left),
            }
        )
    return curve


def _benchmarks(
    wrong: np.ndarray, slots: list[int], input_ids: ArrayLike | None
) -> list[dict]:
    """Compute record and exact-input oracle ceilings, averaging across indistinguishable records."""
    errors = int(wrong.sum())
    result = [
        {
            "review_percent": pct,
            "reviewed_rows": k,
            "review_fraction": k / len(wrong),
            "random_queue_capture": k / len(wrong) if errors else None,
            "row_oracle_capture": _ratio(min(k, errors), errors),
        }
        for pct, k in enumerate(slots)
    ]
    if input_ids is not None:
        identities = _vector(
            np.asarray(input_ids, dtype=object), "input_ids", len(wrong)
        )
        groups, _ = pd.factorize(identities)
        if np.any(groups < 0):
            raise ValueError("Missing model input identity in the exact-input oracle.")
        sizes = np.bincount(groups)
        mistakes = np.bincount(groups, weights=wrong)
        rates = mistakes / sizes
        order = np.argsort(-rates, kind="stable")
        rows_before = np.r_[0, np.cumsum(sizes[order])]
        errors_before = np.r_[0, np.cumsum(mistakes[order])]
        for point, k in zip(result, slots, strict=True):
            boundary = np.searchsorted(rows_before[1:], k)
            caught = (
                errors_before[boundary]
                + (k - rows_before[boundary]) * rates[order[boundary]]
            )
            point["exact_input_oracle_capture"] = _ratio(caught, errors)
    return result


class _WeightedRank:
    """Scan only the boundary block after weighting precomputed block-by-group counts.

    The sparse products scale with distinct (block, group) pairs. Repeated phrases
    compress well. With one group per row the work per draw is linear in archive size.
    """

    block_size = 256

    def __init__(
        self, scores: np.ndarray, groups: np.ndarray, wrong: np.ndarray, n_groups: int
    ) -> None:
        """Compress repeated groups in stable review order before generating any draws."""
        self.scores = scores
        self.groups = groups
        self.wrong = wrong
        blocks = np.arange(len(groups)) // self.block_size
        shape = (int(blocks[-1]) + 1, n_groups)
        self.counts = csr_matrix((np.ones(len(groups)), (blocks, groups)), shape=shape)
        self.errors = csr_matrix(
            (np.ones(int(wrong.sum())), (blocks[wrong], groups[wrong])), shape=shape
        )

    def evaluate(
        self,
        weights: np.ndarray,
        total: np.ndarray,
        errors: np.ndarray,
        slots: dict[int, int],
    ) -> dict[str, np.ndarray]:
        """Recompute stable and random-tie capture at each draw's review mass."""
        draws = np.arange(len(weights))
        offsets = np.arange(self.block_size)
        mass = np.vstack(
            [np.zeros(len(draws)), np.cumsum(self.counts @ weights.T, axis=0)]
        )
        error_mass = np.vstack(
            [np.zeros(len(draws)), np.cumsum(self.errors @ weights.T, axis=0)]
        )

        def block_rows(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Gather one potentially different rank block for each draw."""
            rows = np.minimum(
                block[:, None] * self.block_size + offsets, len(self.groups) - 1
            )
            return rows, weights[draws[:, None], self.groups[rows]]

        def prefix(position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Read the exact cumulative group and error mass before each given record."""
            block, stop = np.divmod(position, self.block_size)
            rows, part = block_rows(block)
            part = part * (offsets < stop[:, None])
            return mass[block, draws] + part.sum(axis=1), error_mass[block, draws] + (
                part * self.wrong[rows]
            ).sum(axis=1)

        result = {}
        for pct, k in slots.items():
            quota = total * (k / len(self.groups))
            block = np.minimum((mass[1:] < quota).sum(axis=0), len(mass) - 2)
            rows, part = block_rows(block)
            cumulative = np.cumsum(part, axis=1)
            remaining = quota - mass[block, draws]
            last = np.minimum(
                (cumulative < remaining[:, None]).sum(axis=1), self.block_size - 1
            )
            last_row = rows[draws, last]
            unreviewed = np.clip(
                cumulative[draws, last] - remaining, 0, part[draws, last]
            )
            caught = (
                error_mass[block, draws]
                + np.cumsum(part * self.wrong[rows], axis=1)[draws, last]
            )
            caught -= unreviewed * self.wrong[last_row]
            boundary = self.scores[last_row]
            left = np.searchsorted(self.scores, boundary, side="left")
            right = np.searchsorted(self.scores, boundary, side="right")
            lower_mass, lower_errors = prefix(left)
            upper_mass, upper_errors = prefix(right)
            share = np.clip(_rates(quota - lower_mass, upper_mass - lower_mass), 0, 1)
            expected = lower_errors + share * (upper_errors - lower_errors)
            accepted_mass = total - quota
            result[f"capture_at_{pct}"] = _rates(caught, errors)
            result[f"random_tie_capture_at_{pct}"] = _rates(expected, errors)
            result[f"accepted_accuracy_at_{pct}"] = _rates(
                accepted_mass - errors + caught, accepted_mass
            )
        return result


def _paired(
    points: dict[str, dict],
    draws: dict[str, dict],
    references: Sequence[str],
    config: BootstrapConfig,
) -> dict:
    """Summarize paired method-minus-reference differences on metrics shared by the two methods."""
    paired = {}
    for name, method in points.items():
        paired[name] = {}
        for reference in references:
            if name == reference:
                continue
            baseline = points[reference]
            difference = {}
            for key, value in method.items():
                if key in baseline:
                    estimate = (
                        value - baseline[key]
                        if value is not None and baseline[key] is not None
                        else None
                    )
                    difference[key] = {
                        "estimate": estimate,
                        "ci95": None,
                        "bootstrap_mean": None,
                    }
            valid = [
                key
                for key, metric in difference.items()
                if metric["estimate"] is not None
            ]
            if draws and valid:
                samples = np.column_stack(
                    [draws[name][key] - draws[reference][key] for key in valid]
                )
                estimates = np.asarray([difference[key]["estimate"] for key in valid])
                difference.update(
                    intervals(estimates, samples, replace(config, metrics=tuple(valid)))
                )
            paired[name][reference] = difference
    return paired


def _bootstrap_draws(
    group: np.ndarray,
    wrong: np.ndarray,
    rankings: dict[str, _WeightedRank],
    group_sums: dict[str, dict[str, np.ndarray]],
    points: dict[str, dict],
    slots: dict[int, int],
    config: BootstrapConfig,
) -> dict[str, dict[str, np.ndarray]]:
    """Apply shared positive group weights to nonlinear ranks and fixed operating statistics."""
    if not rankings:
        return {}
    draws = {
        name: {key: np.empty(config.replicates) for key in point}
        for name, point in points.items()
    }
    rng = np.random.default_rng(config.seed)
    rows_by_group = np.bincount(group)
    errors_by_group = np.bincount(group, weights=wrong)
    n_groups = len(rows_by_group)
    n_blocks = (len(group) + _WeightedRank.block_size - 1) // _WeightedRank.block_size
    batch_size = min(64, max(1, 1_000_000 // max(n_groups, n_blocks)))
    for start in range(0, config.replicates, batch_size):
        end = min(start + batch_size, config.replicates)
        weights = rng.exponential(size=(end - start, n_groups))
        total, errors = weights @ rows_by_group, weights @ errors_by_group
        observed = 1 - errors / total
        for name, ranking in rankings.items():
            sample = ranking.evaluate(weights, total, errors, slots)
            counts = {key: weights @ data for key, data in group_sums[name].items()}
            sample.update(
                fixed_threshold_review_fraction=1 - counts["accepted"] / total,
                fixed_threshold_error_capture=_rates(
                    errors - counts["accepted_errors"], errors
                ),
                fixed_threshold_accepted_accuracy=_rates(
                    counts["accepted"] - counts["accepted_errors"], counts["accepted"]
                ),
            )
            if "probability" in counts:
                mean = counts["probability"] / total
                sample.update(
                    mean_probability=mean,
                    brier=counts["loss"] / total,
                    absolute_error_pp=100 * abs(mean - observed),
                )
            if "atc" in counts:
                estimated = counts["atc"] / total
                sample.update(
                    atc_accuracy=estimated,
                    atc_absolute_error_pp=100 * abs(estimated - observed),
                )
            for key, value in sample.items():
                draws[name][key][start:end] = value
    return draws


def comparison_report(
    correct: ArrayLike,
    confidence: Mapping[str, ArrayLike],
    *,
    groups: ArrayLike,
    development_confidence: Mapping[str, ArrayLike],
    probabilities: Mapping[str, ArrayLike] | None = None,
    calibration_confidence: Mapping[str, ArrayLike] | None = None,
    calibration_correct: ArrayLike | None = None,
    slices: Mapping[str, ArrayLike] | None = None,
    input_ids: ArrayLike | None = None,
    references: Sequence[str] = ("entropy", "decoder_only"),
    replicates: int = BootstrapConfig.replicates,
    seed: int = BootstrapConfig.seed,
) -> dict[str, Any]:
    """Compare frozen score vectors on one archive and return aggregate JSON-safe measurements.

    Args:
        correct: Raw emitted-set exact match against each original row's own reference.
        confidence: Higher-is-better ranks in manifest order, including negated baseline entropy.
        groups: Connected normalized COD/source-record component IDs from linked_groups.
        development_confidence: Same methods on the donor threshold-development partition.
        probabilities: Calibrated probability vectors for the methods with a probability forecast.
        calibration_confidence: Donor calibration scores for optional Average Thresholded Confidence.
        calibration_correct: Matched calibration outcomes, also the carried-forward accuracy forecast.
        slices: Evaluation-only masks, intersected with each global review queue.
        input_ids: Exact model inputs for the optional retrospective phrase-level oracle.
        references: Methods against which to report paired differences.
        replicates: Shared group-weight draws. Zero gives point estimates only.
        seed: Seed for reproducible Bayesian bootstrap weights.

    Returns:
        Original-record counts, descriptive rates, and paired within-archive Bayesian intervals.
        Earlier rows stay accepted when ranks tie. Each original review budget retains the floor
        of the nominal accepted count (at least one row for positive accepted coverage).
        Undefined rates are null. Absolute forecast errors are in percentage points.
    """
    correct = _binary(correct, "correct")
    n = len(correct)
    wrong = ~correct
    raw_groups = _vector(groups, "groups", n)
    if raw_groups.dtype.kind not in "iu":
        raise ValueError("Expected integer connected-group IDs.")
    distinct, group = np.unique(raw_groups, return_inverse=True)
    n_groups = len(distinct)
    masks = {name: _binary(mask, name, n) for name, mask in (slices or {}).items()}
    if (
        not confidence
        or set(confidence) != set(development_confidence)
        or set(references) - confidence.keys()
    ):
        raise ValueError(
            "Confidence, threshold-development and reference methods must match."
        )
    probabilities = probabilities or {}
    if probabilities.keys() - confidence.keys() or (calibration_confidence is None) != (
        calibration_correct is None
    ):
        raise ValueError(
            "Supply matching probability methods and paired calibration scores/outcomes."
        )
    if (
        calibration_confidence is not None
        and calibration_confidence.keys() - confidence.keys()
    ):
        raise ValueError("Unknown calibration method.")
    donor = (
        _binary(calibration_correct, "calibration_correct")
        if calibration_correct is not None
        else None
    )
    config = BootstrapConfig(replicates=replicates, seed=seed)
    if replicates != 0:
        config.validate()
    curve_slots = [n - max(1, (100 - pct) * n // 100) for pct in range(100)] + [n]
    slots = {pct: curve_slots[pct] for pct in (20, 50)}
    benchmarks = _benchmarks(wrong, curve_slots, input_ids)
    status = "disabled" if not replicates else "complete"
    if replicates and (n_groups < 2 or not references or len(confidence) < 2):
        status = "insufficient_groups" if n_groups < 2 else "no_comparisons"
    bootstrap = status == "complete"
    accuracy = float(correct.mean())
    report = {
        "rows": n,
        "groups": n_groups,
        "errors": int(wrong.sum()),
        "observed_accuracy": accuracy,
        "benchmarks": {str(pct): benchmarks[pct] for pct in slots},
        "benchmark_curve": benchmarks,
        "methods": {},
        "bootstrap": {
            "weighting": "bayesian",
            "unit": "connected normalized COD/source-record group within archive",
            "group_weights": "Shared Dirichlet(1,...,1)",
            "replicates": replicates,
            "seed": seed,
            "confidence": config.confidence,
            "status": status,
            "budget": "Review the original slot fraction of weighted row mass, including a fractional boundary row.",
        },
    }
    if donor is not None:
        donor_accuracy = float(donor.mean())
        report["development_accuracy"] = {
            "rows": len(donor),
            "forecast": donor_accuracy,
            "absolute_error_pp": 100 * abs(donor_accuracy - accuracy),
        }
    points, rankings, group_sums = {}, {}, {}
    donor_rows = None
    for name, values in confidence.items():
        score = _scores(values, name, n)
        dev = _scores(development_confidence[name], f"{name} development", donor_rows)
        donor_rows = len(dev)
        threshold = review_cutoff(dev)
        review = score < threshold
        fixed = _queue(review, wrong, masks)
        fixed.update(
            threshold=threshold,
            development_rows=len(dev),
            development_review_fraction=float((dev < threshold).mean()),
        )
        aggregates = {"accepted": ~review, "accepted_errors": ~review & wrong}
        point = {
            "fixed_threshold_review_fraction": fixed["review_fraction"],
            "fixed_threshold_error_capture": fixed["error_capture"],
            "fixed_threshold_accepted_accuracy": fixed["accepted_accuracy"],
        }
        forecasts = {}
        if name in probabilities:
            probability = _scores(probabilities[name], f"{name} probability", n)
            if np.any((probability < 0) | (probability > 1)):
                raise ValueError(f"{name} probabilities must lie in [0, 1].")
            loss = (probability - correct) ** 2
            mean = float(probability.mean())
            forecasts.update(
                mean_probability=mean,
                brier=float(loss.mean()),
                absolute_error_pp=100 * abs(mean - accuracy),
            )
            point.update(forecasts)
            aggregates.update(probability=probability, loss=loss)
        if calibration_confidence is not None and name in calibration_confidence:
            calibration = _scores(
                calibration_confidence[name], f"{name} calibration", len(donor)
            )
            atc, accepted_atc = _atc(calibration, donor, score)
            forecasts.update(
                atc, atc_absolute_error_pp=100 * abs(atc["atc_accuracy"] - accuracy)
            )
            point.update(
                atc_accuracy=atc["atc_accuracy"],
                atc_absolute_error_pp=forecasts["atc_absolute_error_pp"],
            )
            aggregates["atc"] = accepted_atc
        order = np.argsort(-score, kind="stable")[::-1]
        ranked = score[order]
        curve = _capture_curve(ranked, wrong[order], curve_slots)
        budgets = {}
        for pct, k in slots.items():
            selected = np.zeros(n, dtype=bool)
            selected[order[:k]] = True
            random_review = selected.astype(float) if masks else None
            tied = curve[pct]["boundary_tie_rows"]
            if tied and random_review is not None:
                tied_slots = curve[pct]["boundary_tie_reviewed_rows"]
                left = k - tied_slots
                random_review[order[left : left + tied]] = tied_slots / tied
            queue = _queue(selected, wrong, masks, random_review)
            queue.update(curve[pct])
            point.update(
                {
                    f"capture_at_{pct}": queue["error_capture"],
                    f"random_tie_capture_at_{pct}": queue["random_tie_error_capture"],
                    f"accepted_accuracy_at_{pct}": queue["accepted_accuracy"],
                }
            )
            budgets[str(pct)] = queue
        report["methods"][name] = {
            "review": budgets,
            "capture_curve": curve,
            "fixed_threshold": fixed,
            "forecast": forecasts,
        }
        points[name] = point
        if bootstrap:
            rankings[name] = _WeightedRank(ranked, group[order], wrong[order], n_groups)
            group_sums[name] = {
                key: np.bincount(group, weights=v, minlength=n_groups)
                for key, v in aggregates.items()
            }
    draws = _bootstrap_draws(group, wrong, rankings, group_sums, points, slots, config)
    report["paired_comparisons"] = _paired(points, draws, references, config)
    return report
