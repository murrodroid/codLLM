import numpy as np
import pandas as pd
import pytest

from codllm.metrics import _chapter_block_codes, _micro_precision_recall_f1
from experiments.publication_review_f1 import review_f1_curves


def test_review_corrects_the_whole_set_and_keeps_unreviewed_f1_separate() -> None:
    """Check both populations against direct scoring, including a tie and a partial multi-code match."""
    rows = pd.DataFrame(
        {
            "prediction": ["A10.1|B20.0", "A10.2|junk", "", "D40.0"],
            "target": ["A10.1|B20.0", "A10.1|C30.0", "E50.0", "D40.0"],
            "scaled_mean_entropy": [0.1, 0.3, 0.3, 0.8],
            "combined": [0.9, 0.2, 0.2, 0.6],
            "exact_match": [True, False, False, True],
        }
    )
    targets = [set(value.split("|")) for value in rows["target"]]
    predictions = [
        set(value.split("|")) if value else set() for value in rows["prediction"]
    ]
    # Most certain first. Earlier rows win the tie between rows 1 and 2.
    accepted_order = {"entropy": [0, 1, 2, 3], "combined": [0, 3, 1, 2]}
    report = {"rows": 4, "errors": 2, "methods": {}}
    for method, order in accepted_order.items():
        capture = []
        for pct in range(101):
            keep = max(1, (100 - pct) * 4 // 100) if pct < 100 else 0
            caught = sum(not rows.at[i, "exact_match"] for i in order[keep:])
            capture.append(
                {
                    "review_percent": pct,
                    "reviewed_rows": 4 - keep,
                    "error_capture": caught / 2,
                }
            )
        report["methods"][method] = {"capture_curve": capture}

    curves = review_f1_curves(rows, "target", "|", report)
    for method, curve in curves.items():
        assert [p["review_percent"] for p in curve] == list(range(0, 101, 10))
        for point in curve:
            kept = accepted_order[method][: point["unreviewed_rows"]]
            assert point["reviewed_rows"] + len(kept) == len(rows)
            for level in ("full_code", "block"):
                pred = (
                    predictions
                    if level == "full_code"
                    else list(map(_chapter_block_codes, predictions))
                )
                gold = (
                    targets
                    if level == "full_code"
                    else list(map(_chapter_block_codes, targets))
                )
                final = [pred[i] if i in kept else gold[i] for i in range(len(rows))]
                assert point[level]["whole_archive_micro_f1"] == pytest.approx(
                    _micro_precision_recall_f1(final, gold)["micro_f1"]
                )
                if kept:
                    expected = _micro_precision_recall_f1(
                        [pred[i] for i in kept], [gold[i] for i in kept]
                    )
                    assert point[level]["unreviewed_micro_f1"] == pytest.approx(
                        expected["micro_f1"]
                    )
                else:
                    assert point[level]["unreviewed_micro_f1"] is None

    rows.loc[0, "combined"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        review_f1_curves(rows, "target", "|", report)
