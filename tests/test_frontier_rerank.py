"""Small CPU checks for the four validation arms and linked-group separation."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from codllm.evaluation.splitting import linked_groups
from experiments.frontier_rerank import candidate_matrix, crossfit, fold_ids, hierarchy_choice, orders, proposals
from experiments.frontier_search import SearchResult


def request() -> dict:
    """A synthetic ordinary and historical proposal outside a two-path A3 pool."""
    paths = [("A",), ("B",)]
    result = SearchResult(paths[0], paths, {paths[0]: -1.0, paths[1]: -2.0}, paths)
    votes = Counter({frozenset(key): 0.1 for key in ["A", "CD", "E", "F", "G"]})
    data = proposals(result, frozenset("CD"), (0.6, 8, votes, Counter()), Counter(), Counter())
    data["confidence"] = -0.5
    return data


def test_new_candidates_and_ties() -> None:
    """Deduplicate by unordered set, keep A3 ties, and never prefer an unsupported path."""
    data = request()
    assert data["pool"] == [["A"], ["B"], ["C", "D"], ["E"], ["F"]]
    assert orders(["D", "C"]) == [("C", "D"), ("D", "C")]
    fixed = candidate_matrix(data, False)
    assert len(fixed) == 2
    data["hierarchy"][2] = -1.0
    assert hierarchy_choice(data) == frozenset("A")
    data["hierarchy"][2] = -0.8
    assert hierarchy_choice(data) == frozenset("CD")
    assert len(candidate_matrix(data, True)) == 5
    np.testing.assert_array_equal(fixed, candidate_matrix(data, False))


def test_linked_components() -> None:
    """Repeated descriptions and linked records must stay together even across sources."""
    frame = pd.DataFrame(dict(source_id=list("abbb"), record_id=list("1223"), cod_key=list("aabc")))
    folds = fold_ids(linked_groups(frame, by_cod=True), 2)
    assert folds[0] == folds[1] == folds[2] != folds[3]


@pytest.mark.parametrize("expand", [False, True])
def test_crossfit_excludes_own_labels(expand: bool) -> None:
    """Changing every reference in a scored fold cannot change that fold's predictions."""
    data = [request() for _ in range(100)]
    folds = np.repeat(fold_ids(np.arange(100)), 2)
    indices = np.repeat(np.arange(100), 2)
    weights = np.full(len(indices), 0.5)
    labels = [frozenset("CD" if i % 4 else "A") for i in range(len(indices))]
    changed = [frozenset("B") if f == 0 else y for f, y in zip(folds, labels, strict=True)]
    with threadpool_limits(limits=1):
        first, second = [crossfit(data, indices, y, weights, folds, expand=expand)[0] for y in (labels, changed)]
    assert set(first) == {frozenset("CD" if expand else "A")}
    assert all(a == b for a, b, f in zip(first, second, folds, strict=True) if f == 0)
    folds[0] = (folds[0] + 1) % 5
    with pytest.raises(ValueError, match="crossed folds"):
        crossfit(data, indices, labels, weights, folds, expand=expand)


def test_external_fit() -> None:
    """Apply a validation-only fit to fresh unlabeled candidate pools of a different size."""
    data = [request() for _ in range(80)]
    with threadpool_limits(limits=1):
        chosen, scores = crossfit(
            data, np.arange(80), [frozenset("B")] * 80, np.ones(80), fold_ids(np.arange(80)),
            expand=False, external=[request(), request()],
        )
    assert chosen == [frozenset("B")] * 2
    assert (scores > 0.5).all()


def test_holdout_boundaries() -> None:
    """Archive exclusion permits wording overlap but rejects held-out training and repeated identities."""
    from experiments.frontier_b2_holdouts import check_partitions

    train = pd.DataFrame(dict(row_uid=["a"], source_id=["first"], cod_key=["same"]))
    val = pd.DataFrame(dict(row_uid=["b"], source_id=["first"], cod_key=["different"]))
    target = pd.DataFrame(dict(row_uid=["c"], source_id=["held"], cod_key=["same"]))
    check_partitions("held", train, val, target)
    with pytest.raises(ValueError, match="archive"):
        check_partitions("held", train, val.assign(source_id="held"), target)
    with pytest.raises(ValueError, match="identity"):
        check_partitions("held", train, val, target.assign(row_uid="a"))
