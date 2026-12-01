"""Evaluation of review queues on matched, original records."""

import json

import numpy as np
import pandas as pd
import pytest

from codllm.uncertainty import correctness
from codllm.uncertainty.comparison import comparison_report


def test_stable_review_and_expected_boundary_tie_use_the_global_queue() -> None:
    """Keep earlier manifest rows on tied confidence and count slices in that queue."""
    confidence = [0.2, 0.2, 0.2, 0.8, 0.8, 0.9]
    report = comparison_report(
        [True, False, True, False, True, True],
        {"entropy": confidence},
        groups=[11, 11, 11, 12, 12, 15],
        development_confidence={
            "entropy": [0.1, 0.2, 0.2, 0.2, 0.8, 0.8, 0.9, 0.9, 1, 1]
        },
        slices={"rare": [0, 1, 0, 1, 0, 0], "empty": [0] * 6},
        input_ids=["x", "x", "x", "y", "y", "z"],
        references=(),
        replicates=0,
    )
    method = report["methods"]["entropy"]
    review = method["review"]["20"]
    assert review["reviewed_rows"] == 2
    assert review["reviewed_errors"] == 1
    assert review["error_capture"] == 0.5
    assert review["accepted_accuracy"] == 0.75
    assert review["boundary_tie_rows"] == 3
    assert review["boundary_tie_reviewed_rows"] == 2
    assert review["random_tie_error_capture"] == pytest.approx(1 / 3)
    assert review["slices"]["rare"]["errors"] == 2
    assert review["slices"]["rare"]["reviewed_rows"] == 1
    assert review["slices"]["rare"]["error_capture"] == 0.5
    assert review["slices"]["rare"]["random_tie_error_capture"] == pytest.approx(1 / 3)
    assert review["slices"]["empty"]["rows"] == 0
    assert review["slices"]["empty"]["error_capture"] is None
    assert method["review"]["50"]["accepted_accuracy"] == pytest.approx(2 / 3)
    assert method["fixed_threshold"]["threshold"] == 0.2
    assert method["fixed_threshold"]["development_review_fraction"] == 0.1
    assert method["fixed_threshold"]["reviewed_rows"] == 0
    assert report["benchmarks"]["20"]["random_queue_capture"] == pytest.approx(1 / 3)
    assert report["benchmarks"]["20"]["row_oracle_capture"] == 1.0
    assert report["benchmarks"]["20"]["exact_input_oracle_capture"] == 0.5
    curve = method["capture_curve"]
    assert [point["review_percent"] for point in curve] == list(range(101))
    assert [curve[i]["review_fraction"] for i in [0, 20, 50, 100]] == [0, 2 / 6, 0.5, 1]
    assert [curve[i]["error_capture"] for i in [0, 20, 50, 100]] == [0, 0.5, 0.5, 1]
    assert curve[20]["random_tie_error_capture"] == pytest.approx(1 / 3)
    assert report["benchmark_curve"][50]["exact_input_oracle_capture"] == pytest.approx(
        2 / 3
    )
    assert report["benchmark_curve"][100]["exact_input_oracle_capture"] == 1
    json.dumps(report, allow_nan=False)


def test_donor_calibration_forecasts_archive_accuracy_without_using_archive_labels() -> (
    None
):
    """Use separate donor partitions for operational review and accuracy forecasting."""
    probabilities = [0.2, 0.4, 0.8, 0.9]
    report = comparison_report(
        [True, True, False, True],
        {"entropy": [-2, -1, -0.5, 0], "decoder_only": probabilities},
        groups=[2, 2, 4, 7],
        development_confidence={
            "entropy": [-3, -2, -1, 0, 0],
            "decoder_only": [0.1, 0.4, 0.4, 0.6, 0.6],
        },
        calibration_confidence={
            "entropy": [-4, -3, -1, -1, 0],
            "decoder_only": [0, 0, 0, 0.6, 0.9],
        },
        calibration_correct=[True, False, True, False, False],
        probabilities={"decoder_only": probabilities},
        replicates=0,
    )
    assert report["observed_accuracy"] == 0.75
    assert report["development_accuracy"]["forecast"] == 0.4
    assert report["development_accuracy"]["absolute_error_pp"] == pytest.approx(35)
    entropy = report["methods"]["entropy"]["forecast"]
    assert "brier" not in entropy
    assert "mean_probability" not in entropy
    assert entropy["atc_threshold"] == 0
    assert entropy["atc_accuracy"] == 0.25
    decoder = report["methods"]["decoder_only"]
    forecast = decoder["forecast"]
    assert forecast["atc_threshold"] == 0.6
    assert forecast["atc_accuracy"] == 0.5
    assert forecast["atc_absolute_error_pp"] == 25
    assert forecast["mean_probability"] == pytest.approx(0.575)
    assert forecast["absolute_error_pp"] == pytest.approx(17.5)
    assert forecast["brier"] == pytest.approx((0.64 + 0.36 + 0.64 + 0.01) / 4)
    assert decoder["fixed_threshold"]["reviewed_rows"] == 1
    assert decoder["fixed_threshold"]["accepted_error_rate"] == pytest.approx(1 / 3)


def test_bayesian_differences_recompute_weighted_budget_and_respect_connected_groups() -> (
    None
):
    """A two-group archive has a closed-form capture difference for every draw."""
    wrong_rows, right_rows = 702, 1089
    errors = np.arange(wrong_rows + right_rows) < wrong_rows
    confidence = {
        "entropy": errors.astype(float),
        "decoder_only": errors.astype(float),
        "combined": (~errors).astype(float),
    }
    report = comparison_report(
        ~errors,
        confidence,
        groups=np.where(errors, 88, 22),
        development_confidence=confidence,
        probabilities={
            "decoder_only": confidence["decoder_only"],
            "combined": confidence["combined"],
        },
        replicates=73,
    )
    pairs = report["paired_comparisons"]
    np.testing.assert_array_equal(
        pairs["decoder_only"]["entropy"]["capture_at_20"]["ci95"], [0, 0]
    )
    rng = np.random.default_rng(777)
    right_weight, wrong_weight = rng.exponential(size=(73, 2)).T
    correct_mass, error_mass = right_rows * right_weight, wrong_rows * wrong_weight
    for pct, slots in [(20, 359), (50, 896)]:
        quota = slots / len(errors) * (error_mass + correct_mass)
        expected = (
            np.minimum(error_mass, quota) - np.maximum(0, quota - correct_mass)
        ) / error_mass
        metric = pairs["combined"]["entropy"][f"capture_at_{pct}"]
        assert metric["estimate"] == pytest.approx(min(slots, wrong_rows) / wrong_rows)
        assert metric["bootstrap_mean"] == pytest.approx(expected.mean())
        np.testing.assert_allclose(
            metric["ci95"], np.quantile(expected, [0.025, 0.975])
        )
    assert pairs["combined"]["decoder_only"]["brier"]["estimate"] == -1
    np.testing.assert_allclose(
        pairs["combined"]["decoder_only"]["brier"]["ci95"], [-1, -1]
    )


def test_weighted_stable_and_random_boundary_ties_with_interleaved_groups() -> None:
    """A constant score keeps manifest tie order while random tie capture equals the review fraction."""
    groups = np.tile([0, 1, 2], 301)
    wrong = groups == 0
    scores = {"entropy": np.zeros(len(groups)), "decoder_only": (~wrong).astype(float)}
    report = comparison_report(
        ~wrong, scores, groups=groups, development_confidence=scores, replicates=9
    )
    expected_stable, expected_random = [], []
    fraction = 181 / len(groups)
    for draw in np.random.default_rng(777).exponential(size=(9, 3)):
        target = fraction * (301 * sum(draw))
        remaining, caught = target, 0.0
        for group in reversed(groups):
            reviewed = min(remaining, draw[group])
            if group == 0:
                caught += reviewed
            remaining -= reviewed
            if remaining == 0:
                break
        error_mass = 301 * draw[0]
        oracle = min(target / error_mass, 1)
        expected_stable.append(oracle - caught / error_mass)
        expected_random.append(oracle - fraction)
    pair = report["paired_comparisons"]["decoder_only"]["entropy"]
    for key, expected in [
        ("capture_at_20", expected_stable),
        ("random_tie_capture_at_20", expected_random),
    ]:
        assert pair[key]["bootstrap_mean"] == pytest.approx(np.mean(expected))
        np.testing.assert_allclose(
            pair[key]["ci95"], np.quantile(expected, [0.025, 0.975])
        )


@pytest.mark.parametrize(
    ("outcomes", "cutoff", "accepted"),
    [
        ([True, True, True, False], 0.8, 0.5),
        ([False] * 4, np.nextafter(0.8, np.inf), 0.0),
        ([True] * 4, 0.2, 1.0),
    ],
)
def test_shared_atc_cutoff_favors_fewer_accepts_at_equal_distance(
    outcomes: list[bool], cutoff: float, accepted: float
) -> None:
    """Deploy the same inclusive donor threshold in the estimator and the archive report."""
    confidence = np.array([0.2, 0.2, 0.8, 0.8])
    assert correctness.atc_cutoff(confidence, np.array(outcomes)) == cutoff
    result = comparison_report(
        [True, False, False, True],
        {"entropy": confidence},
        groups=[1, 1, 2, 2],
        development_confidence={"entropy": [0.2] * 4},
        calibration_confidence={"entropy": confidence},
        calibration_correct=outcomes,
        references=(),
        replicates=0,
    )
    forecast = result["methods"]["entropy"]["forecast"]
    assert forecast["atc_threshold"] == cutoff
    assert forecast["atc_comparison"] == ">="
    assert forecast["atc_accuracy"] == accepted


def test_zero_errors_all_reviewed_and_empty_strata_are_json_safe() -> None:
    """Undefined rates carry their denominator and serialize as JSON null."""
    report = comparison_report(
        [True, True],
        {"entropy": [-1, -1], "decoder_only": [0.4, 0.4]},
        groups=[1, 2],
        development_confidence={"entropy": [0, 1], "decoder_only": [0.5, 0.7]},
        calibration_confidence={"entropy": [-1, -1], "decoder_only": [0.4, 0.4]},
        calibration_correct=[False, False],
        slices={"none": [False, False]},
        replicates=3,
    )
    assert report["methods"]["entropy"]["review"]["20"]["error_capture"] is None
    assert report["methods"]["entropy"]["fixed_threshold"]["accepted_accuracy"] is None
    assert report["methods"]["decoder_only"]["forecast"]["atc_accuracy"] == 0
    assert (
        report["paired_comparisons"]["decoder_only"]["entropy"]["capture_at_20"]["ci95"]
        is None
    )
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"correct": [True, None]},
        {"correct": pd.Series([True, pd.NA], dtype="boolean")},
        {"confidence": {"entropy": [1.0, np.nan]}},
        {"probabilities": {"entropy": [-0.5, 0.8]}},
        {"development_confidence": {"entropy": []}},
        {"slices": {"rare": [1]}},
        {"groups": [1]},
        {"calibration_confidence": {"entropy": [-1, 0]}},
        {"replicates": -1},
    ],
)
def test_invalid_or_unpaired_inputs_are_rejected(changes: dict) -> None:
    """Incomplete operating partitions and malformed confidence inputs must fail loudly."""
    args = {
        "correct": [True, False],
        "confidence": {"entropy": [0, 1]},
        "groups": [1, 2],
        "development_confidence": {"entropy": [0, 1]},
        "references": (),
        "replicates": 0,
        **changes,
    }
    with pytest.raises(ValueError):
        comparison_report(**args)
