"""Synthetic CPU regression tests for entropy-only review, pair alignment and error capture."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from codllm.config import Config
from codllm.uncertainty.signals import compute_batch_signals
from experiments.frontier_entropy import average_entropy, performance, pooled, set_errors
from experiments.publication_frontier_rerank import breakdown
from test_icd10h_decoder_runtime import local_components


def test_entropy_pooling_and_stops() -> None:
    """Confident but incompatible distributions give positive pooled entropy."""
    first = torch.tensor([[[0.0, 1.0], [0.5, 0.5], [0.0, 1.0]]])
    tokens = torch.tensor([[2, 1, 0]])
    assert average_entropy(first, tokens, 1, 0).item() == 0
    assert average_entropy((first + first.flip(-1)) / 2, tokens, 1, 0).item() == pytest.approx(math.log(2))
    assert average_entropy(first, tokens * 0, 1, 0).item() == 1e9


def test_same_model_unchanged() -> None:
    """Repeating one frozen model cannot change its entropy or greedy predictions."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        model, tokenizer = local_components()
    model.eval()
    cfg = Config(device=torch.device("cpu"), max_target_length=6)
    texts = ["x", "A B"]
    pred, scores = pooled([model, model, model], tokenizer, cfg, texts)
    single = compute_batch_signals(
        model, tokenizer, texts, device="cpu", max_source_length=cfg.max_source_length,
        max_new_tokens=cfg.resolved_max_target_length(),
    )[1.0]
    assert pred == [s.prediction for s in single]
    np.testing.assert_allclose(scores, [s.mean_entropy for s in single], atol=1e-5)


def test_referral_accounting() -> None:
    """A fixed budget ranks on confidence, independently of chosen probability thresholds."""
    frame = pd.DataFrame(dict(label=["A,B", "B", "B", "C", "D"], cod_key=list("abbcd")))
    errors = set_errors(frame, pd.Series([["B", "A"], ["A"], ["B"], ["C"], ["E"]]))
    result = performance(frame, errors, np.array([0.6, 0.1, 0.5, 0.8, 0.2]), 0.4)
    assert result["20"]["caught"] == 1
    assert result["20"]["single_once"]["caught"] == 0
    assert result["20"]["accepted_accuracy"] == 0.75
    assert result["selected"]["tp"] == 2
    assert result["selected"]["fp"] == 0
    hits = {name: ~errors for name in ("a3", "greedy", "ordinary", "b2", "b2_b3")}
    slices = breakdown(frame, [frozenset(s.split(",")) for s in frame.label], hits)
    assert slices["single"]["records"] == 4
    assert slices["single_once"]["records"] == 2
    assert slices["once"]["b2"]["exact"] == 2


def test_decoder_report_tracks_fixed_errors(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the two rankings on the same error events and align paired rows by UID."""
    import json
    from experiments import frontier_council_comparison as paired
    from experiments.frontier_entropy import decoder_report
    from codllm.evaluation.campaign_analysis import file_sha256

    target = pd.DataFrame(dict(row_uid=list("abcdef"), cod_key=list("aabbcd"), label=["A"] * 6))
    monkeypatch.setattr(paired, "shared", lambda root, full: target)
    output = tmp_path / "test"
    subset = tmp_path / "pair"
    output.mkdir()
    subset.mkdir()
    path = tmp_path / "baseline.parquet"
    baseline = target[["row_uid"]].assign(
        prediction=list("BAAAAA"), exact_match=[False, True, True, True, True, True],
        combined=[0.1, 0.9, 0.8, 0.6, 0.2, 0.5], scaled_mean_entropy=np.arange(6),
    )
    baseline.to_parquet(path, index=False)
    monkeypatch.setattr(paired, "ORDINARY_TEST", file_sha256(path))
    scores = target[["row_uid"]].assign(
        b2=[["A"]] * 5 + [["B"]], a3=[["A"]] * 6, confidence=[0.8, 0.9, 0.5, 0.6, 0.7, 0.1],
    )
    scores.to_parquet(output / "b2.parquet", index=False)
    scores.iloc[[5, 0]].to_parquet(subset / "b2.parquet", index=False)
    (output / "cutoff.json").write_text('{"threshold": 0.4}')
    decoder_report(tmp_path, output, path, subset)
    report = json.loads((output / "summary.json").read_text())
    assert report["paired_b2_changes"] == 0
    assert report["b2"]["10"]["tp"] == report["ordinary"]["10"]["tp"] == 1
    assert report["b2_on_ordinary_errors"]["10"]["tp"] == 0
    assert report["ordinary_on_b2_errors"]["10"]["tp"] == 0
