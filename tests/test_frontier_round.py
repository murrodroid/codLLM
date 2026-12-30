"""Synthetic CPU coverage of the Frontier review experiments."""

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from codllm.config import Config
from experiments.frontier_rerank import crossfit, fold_ids
from experiments.frontier_archive_sensitivity import token
from experiments.frontier_round import aligned, filtered_test, fit_direct
from experiments.frontier_round_methods import blends, evaluate, group_queues, in_pool, paired_rank, sensitivity


def test_filtered_test_replays_before_exclusion() -> None:
    """Dropping the two lowest confidence rows must change the budget and the review boundary."""
    keys = pd.Series(["clean"] * 19 + ["disputed"] * 2)
    index = dict(salt="test", active=[token("test", "disputed")], csv_sha256="fixture")
    scores = {"C1b": -np.arange(21)}
    errors = np.arange(21) >= 18
    expected = {
        "5": dict(tp=2, fp=0, tn=18, fn=1),
        "10": dict(tp=3, fp=0, tn=18, fn=0),
        "20": dict(tp=3, fp=2, tn=16, fn=0),
    }
    saved = {"ordinary": {"C1b": {"row": expected}}}
    result = filtered_test(index, keys, scores, errors, np.ones(21, dtype=bool), saved)["undisputed"]
    assert result["rows"] == 19 and result["errors"] == 1
    assert result["methods"]["C1b"]["5"]["reviewed"] == 1
    assert result["corrected_accuracy"]["C1b"][5] == 1
    expected["10"]["tp"] = 2
    with pytest.raises(ValueError, match="Unfiltered replay changed"):
        filtered_test(index, keys, scores, errors, np.ones(21, dtype=bool), saved)


def test_sensitivity_rebuilds_after_omission() -> None:
    """Omitting any equal-sized group leaves 18 rows and four reviews at 20 percent."""
    x = np.arange(20)
    scores = {"B2": x, "C6": -x}
    checks = sensitivity(scores, x >= 10, x // 2, draws=2)
    assert checks["omit_one_delta_vs_b2"]["C6"]["20"] == [4, 4]
    assert checks["adaptive_tie_range"]["C6"]["20"] == [4, 4, 4]


def test_charged_expansion() -> None:
    """Adaptive review can only use labels from its first two inspections."""
    order = np.arange(8)
    groups = np.array([0, 0, 0, 1, 2, 1, 3, 4])
    errors = order == 3
    result = group_queues(order, groups, errors, 4)
    np.testing.assert_array_equal(np.flatnonzero(result["distinct"]), [0, 3, 4, 6])
    np.testing.assert_array_equal(np.flatnonzero(result["adaptive"]), [0, 1, 3, 5])
    errors[[1, 2, 4, 5, 6, 7]] = True
    second = group_queues(order, groups, errors, 4)
    np.testing.assert_array_equal(result["adaptive"], second["adaptive"])
    for k in (1, 3, 5, 7):
        assert all(flags.sum() == k for flags in group_queues(order, groups, errors, k).values())


def test_blend_ties_and_confusion() -> None:
    """Equal ranks must stay tied and all policies must spend the same integer budget."""
    x = np.arange(21)
    scores = {key: np.ones(len(x)) for key in ("B2", "C1a", "C1b", "C1c", "C1d", "C4", "C6")}
    scores["C6"] = x.astype(float)
    mixed = blends(scores)
    assert len(mixed) == 13 and "C1a+C1d" not in mixed
    np.testing.assert_array_equal(mixed["C1a+C4+C6"], (x + 23) / 3)
    report = evaluate(scores | mixed, x > 17, x // 3, x % 2 == 0)
    assert report["B2"]["row"]["5"]["tp"] == 2
    assert report["B2"]["row"]["5"]["random_tie_caught"] == pytest.approx(2 / 7)
    for methods in report.values():
        for policy in methods.values():
            for pct, k in zip(("5", "10", "20"), (2, 3, 5), strict=True):
                m = policy[pct]
                assert m["tp"] + m["fp"] == k
                assert m["tp"] + m["fn"] == 3
                assert m["tn"] + m["fp"] == 18
                assert m["tp"] - report["B2"]["row"][pct]["tp"] == m["gained"] - m["lost"]


def test_conditional_and_alignment() -> None:
    """Only original A3 sets enter eligibility and each row uses its own ordinary emission."""
    r = dict(
        pool=[["A"], ["B"], ["C"]], base=2, hierarchy=[-1.0, -2.0, 0.0], ordinary=["A"],
        features=[[1], [2], [3]], confidence=-0.1, text="word",
    )
    frame = pd.DataFrame(dict(text=["word"] * 2, prediction=["A", "C"]))
    data = dict(requests=[r], indices=[0, 0])
    _, _, extra, changed = aligned(data, frame, "indices", Config())
    assert changed == 1 and extra[:, -2].tolist() == [1, 0]
    frame.loc[0, "text"] = "other"
    with pytest.raises(ValueError, match="alignment"):
        aligned(data, frame, "indices", Config())
    requests = [r] * 100
    ids = np.arange(100)
    labels = [frozenset(s) for s in "AC" * 50]
    eligible = in_pool(requests, ids, labels)
    assert eligible.sum() == 50
    with threadpool_limits(limits=1):
        chosen, score = crossfit(
            requests, ids, labels, eligible.astype(float), fold_ids(ids),
            expand=False, external=[dict(r, base=1)], normalize_pool=True,
        )
    assert chosen == [frozenset("A")] and score[0] == 1


def test_ranking_and_matched_folds() -> None:
    """Both boosting objectives should flag separable errors and reproduce the result."""
    x = np.arange(200)[:, None].astype(float)
    errors = x[:, 0] > 99
    with threadpool_limits(limits=1):
        score = paired_rank(x, errors, x, rounds=10)
        np.testing.assert_array_equal(score, paired_rank(x, errors, x, rounds=10))
        assert score[errors].mean() < score[~errors].mean()
        direct, counts = fit_direct(x, x, ~errors, np.ones(200), fold_ids(np.arange(200)))
        assert direct[0] > direct[-1] and counts["20"] == 40
    with pytest.raises(ValueError, match="needs errors"):
        paired_rank(x, np.ones(200, dtype=bool), x)
