"""Offline Frontier search checks with a tiny real T5 decoder."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from codllm.config import Config
from codllm.data import DataHandler
from codllm.evaluation.provenance import annotate_provenance
from codllm.evaluation.reference import build_reference
from codllm.models.icd_decoder import configure_decoder
from experiments.frontier_search import SearchResult, score_paths, search
from experiments.publication_frontier_search import compare
from test_icd10h_decoder_runtime import local_components


def test_order_summation_and_count_expansion() -> None:
    """Only summation can beat the singleton, and the extension only enters A3."""
    paths = [("C",), ("A", "B"), ("B", "A"), ("C",)]
    scores = {("C",): -2.0, ("A", "B"): -2.1, ("B", "A"): -2.2, ("A",): -0.5}
    result = SearchResult(("C",), paths, scores, [*paths, ("A",)])
    ranked = result.candidates()
    assert ranked["a1"] == ranked["pair_max"] == [frozenset("C"), frozenset("AB")]
    assert ranked["a2"] == [frozenset("AB"), frozenset("C")]
    assert ranked["a3"][0] == frozenset("A")
    result.beams = [("C",), ("B", "A")]
    assert result.candidates()["a2"] == ranked["a2"]


def test_frozen_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check legal full-path likelihoods, forced edges, count alternatives and encoder alignment."""
    model, tokenizer = local_components()
    codes = ["A00.000", "A00.001", "B01.000", "B02.000", "B03.000"]
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: codes)
    configure_decoder(Config(icd10h_decoder_mode="hierarchy"), model, tokenizer)
    model.eval()
    codec = model.icd10h_codec
    inputs = tokenizer(["x", "A B"], padding=True, return_token_type_ids=False, return_tensors="pt")
    paths = [(codes[0],), (codes[1], codes[2])]
    scores = score_paths(model, inputs, paths, 15)
    for i, path in enumerate(paths):
        ids = codec.encode_targets([",".join(path)], 15)[0]
        row = {key: value[i : i + 1] for key, value in inputs.items()}
        logits = model(**row, decoder_input_ids=torch.tensor([[codec.pad_id, *ids[:-1]]])).logits[0]
        expected = 0.0
        for pos, token in enumerate(ids):
            choices = codec.allowed(ids[:pos], 15 - pos)
            expected += logits[pos, choices].log_softmax(0)[choices.index(token)].item()
        assert scores[i] == pytest.approx(expected, abs=1e-5)
    results = search(model, inputs, 15)
    assert len(results) == 2
    for result in results:
        assert len(result.beams) == 4
        assert all(math.isfinite(x) for x in result.scores.values())
        for path in result.beams:
            assert path[:1] in result.expanded
            if len(path) < 3:
                assert any(p[:-1] == path for p in result.expanded)
        assert set(result.candidates()["a2"]) <= set(result.candidates()["a3"])


def test_paired_search_report(tmp_path: Path) -> None:
    """Map unique inputs back to conflicting rows and keep gold-count diagnostics out of ranking."""
    cfg = Config(publication_eval_enabled=True, evaluation_protocol="cod", training_input=["cod"])
    first, second = "A00.000", "B01.000"
    single, pair = (first,), (first, second)
    frame = annotate_provenance(
        pd.DataFrame(
            {
                "text": ["same", "other", "same"],
                "source_id": ["amsterdam_1854_1926"] * 3,
                "record_id": ["0", "1", "2"],
                "label": [first, ",".join(pair), ",".join(pair)],
            }
        ),
        cfg,
    )
    ref = build_reference(frame.iloc[:1], frame.iloc[:1], None, cfg)
    baseline = {"greedy": [frozenset(single)] * 3}
    result = SearchResult(single, [single], {single: -1.0, pair: -1.1, pair[::-1]: -1.2}, [single, pair])
    report = compare(frame, cfg, ref, baseline, [result, result], np.array([0, 1, 0]), tmp_path)
    assert report["a2"]["exact"] == 1
    assert report["a3"]["exact"] == 2
    assert report["a3"]["metrics"]["description_exact_match"] == 0.75
    assert report["a3"]["top_with_gold_count"]["records"] == 3
    assert report["a3"]["paired"]["greedy"]["gains"] == 2
    assert report["a3"]["paired"]["greedy"]["losses"] == 1
    assert pd.read_parquet(tmp_path / "predictions.parquet").row_uid.tolist() == frame.row_uid.tolist()
