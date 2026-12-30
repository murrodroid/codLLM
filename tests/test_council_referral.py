"""Regression tests for the shared council referral analysis."""

import numpy as np
import pandas as pd

from experiments.publication_council import best_threshold, donor_mask, matrix, review, stack


def test_shared_donor_groups() -> None:
    """Check transitive links and invariance to donor order."""
    frame = pd.DataFrame(dict(
        source_id=list("abbbaa"), row_uid=list("abcdef"), record_id=list("122345"), cod_key=list("aabcde"),
    ))
    mask = donor_mask(frame)
    assert mask[0] == mask[1] == mask[2]
    assert np.array_equal(mask, donor_mask(frame.iloc[::-1])[::-1])


def test_review_boundary_and_orientation() -> None:
    """Check stable acceptance, expected random ties and positive class definition."""
    errors = np.array([False, True, False, True, False, True])
    scores = np.array([0.9, 0.6, 0.9, 0.6, 0.6, 0.1])
    routed, metrics = review(scores, errors, 20)
    assert routed.tolist() == [False, False, False, False, True, True]
    assert metrics["random_tie_caught"] == 1 + 2 / 3
    assert matrix(routed, errors) == dict(tp=1, tn=2, fp=1, fn=2, accuracy=0.5, accepted_accuracy=0.5)
    assert 0.6 < best_threshold(scores, errors) < 0.9
    assert best_threshold(np.array([0.5, 0.5]), np.array([True, False])) == 0


def test_test_labels_unused() -> None:
    """The stacker's probability and threshold do not consume target labels."""
    ids = np.arange(60).astype(str)
    frame = pd.DataFrame(dict(
        source_id="src", row_uid=ids, record_id=ids, cod_key=ids, primary_p=np.linspace(0.1, 0.9, 60),
        vote_support=1.0, block_support=1.0, invalid_fraction=0.0,
    ))
    y = np.arange(60) > 30
    left = stack(frame, y, frame.iloc[:3].assign(label="A"))
    right = stack(frame, y, frame.iloc[:3].assign(label="B"))
    for name in ("augmented_p", "primary_only_p"):
        np.testing.assert_array_equal(left[name][0], right[name][0])
        assert left[name][1] == right[name][1]


def test_global_tie_probabilities() -> None:
    """Boundary ties receive the same fractional chance while preserving the original budget."""
    from experiments.council_referral_slices import weights

    flags, expected = weights(np.array([0.3, 0.3, 0.3, 0.8, 0.8, 0.1]), np.zeros(6, dtype=bool))
    assert flags.tolist() == [False, False, True, False, False, True]
    np.testing.assert_allclose(expected, [1 / 3, 1 / 3, 1 / 3, 0, 0, 1])
    assert expected.sum() == flags.sum()
