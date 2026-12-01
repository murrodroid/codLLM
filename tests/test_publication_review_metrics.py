import numpy as np
import pytest

from codllm.evaluation.scoring import reference_macro_f1
from experiments.publication_review_metrics import corrected_macro


def test_corrected_macro_matches_direct_replacement() -> None:
    """Keep the original reference support through partial matches and prediction-only labels."""
    gold = [{"A", "B"}, {"A"}, {"C"}, {"A"}]
    pred = [{"A", "junk"}, {"C"}, set(), {"A"}]
    order = np.array([2, 0, 3, 1])
    curve = corrected_macro(pred, gold, {"queue": order}, list(range(5)))
    assert curve["reference_labels"] == 3
    for k, point in enumerate(curve["methods"]["queue"]):
        corrected = [gold[i] if i in order[:k] else pred[i] for i in range(len(gold))]
        assert point == pytest.approx(reference_macro_f1(corrected, gold))
