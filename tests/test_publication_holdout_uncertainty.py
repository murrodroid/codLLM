"""Check block metric semantics and exact-input score expansion on CPU fixtures."""

import pandas as pd
import pytest

from codllm.config import Config
from codllm.metrics import _chapter_block_codes, _chapter_block_metric_set
from codllm.uncertainty.rc_curve import UNCERTAINTY_SIGNAL_NAMES
from experiments.publication_holdout_uncertainty import block_micro_f1, expand_scores


def test_block_f1_matches_publication_metric() -> None:
    """Collapse duplicate blocks and pool counts instead of averaging row F1s."""
    predictions = [{"A00.1", "A00.2", "B01.3"}, {"C02.1"}]
    labels = [{"A00.9"}, {"D03.1"}]
    pairs = [
        (_chapter_block_codes(p), _chapter_block_codes(y))
        for p, y in zip(predictions, labels)
    ]
    value = block_micro_f1(pairs)
    expected = _chapter_block_metric_set(predictions, labels, multi_label=True)[
        "chapter_block_micro_f1"
    ]
    assert value == pytest.approx(expected)
    assert value == pytest.approx(2 / 5)


def test_score_reuse_retains_all_original_row_weights() -> None:
    """Identical text reuses scores but retains distinct records and original row order."""
    cfg = Config()
    frame = pd.DataFrame(
        {"row_uid": ["c", "a", "b"], cfg.dataset_text_column: ["x", "y", "x"]}
    )
    unique = [
        {
            "source": text,
            "prediction": code,
            "n_tokens": 1,
            **{signal: value for signal in UNCERTAINTY_SIGNAL_NAMES},
        }
        for text, code, value in [("x", "A00", 0.2), ("y", "B01", 0.7)]
    ]
    result = expand_scores(unique, frame, cfg)
    assert result["row_uid"].tolist() == ["c", "a", "b"]
    assert result["prediction"].tolist() == ["A00", "B01", "A00"]
    assert result["mean_entropy"].tolist() == [0.2, 0.7, 0.2]
