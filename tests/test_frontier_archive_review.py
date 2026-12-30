"""Synthetic regression checks for archive-excluded review counts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from codllm.config import Config
from codllm.data import DataHandler
from codllm.models.icd_decoder import configure_decoder
from experiments.frontier_archive_hierarchy import aligned, hierarchy_scores, selected
from experiments.frontier_archive_lookup import residual_review
from experiments.frontier_archive_review import breakdown, coding_metrics, undisputed_review
from experiments.frontier_archive_sensitivity import exclusion_index, sensitivity, token
from experiments.frontier_search import search
from test_icd10h_decoder_runtime import local_components


def test_exclude_disputes_before_review(tmp_path: Path) -> None:
    """Rebudget after dropping all repeated disputes and preserve stable ties in the remaining rows."""
    sheet = tmp_path / "cases.csv"
    sheet.write_text(
        "Cause of death (normalized),Current codes,Decision (keep / change / unsure),Corrected codes\n"
        'x,"A,B",,\nx,"B,A",,\ny,A,,\ny,B,,\nz,A,,\nz,Excluded,,\n'
    )
    index = exclusion_index(sheet)
    assert index["active"] == [token(index["salt"], "y")]
    keys = pd.Series(["y", "x", "z"] + ["a"] * 8 + ["y"])
    row = np.arange(len(keys))
    errors = np.isin(row, [0, 1, 10, 11])
    scores = dict(C1b=row, C1d=-row, history=np.ones(len(row)))
    result = undisputed_review(index, keys, scores, errors, {"first": row < 6, "last": row >= 6})
    assert result["rows"] == 10 and result["errors"] == 2 and result["excluded_errors"] == 2
    for pct, count in (("5", 1), ("10", 1), ("20", 2)):
        for queue in result["methods"].values():
            assert queue[pct]["reviewed"] == count and queue[pct]["tp"] == 1
            assert queue[pct]["capture"] == 0.5
    assert result["methods"]["history"]["10"]["slices"]["last"]["caught"] == 1
    assert result["methods"]["C1b"]["10"]["slices"]["first"]["caught"] == 1
    assert result["methods"]["C1d"]["10"]["slices"]["last"]["caught"] == 1
    for name, curve in result["corrected_accuracy"].items():
        assert len(curve) == 101 and curve[0] == 0.8 and curve[100] == 1
        assert np.all(np.diff(curve) >= 0)
        for pct in (5, 10, 20):
            assert curve[pct] == 1 - result["methods"][name][str(pct)]["fn"] / 10
    assert result["corrected_accuracy"]["history"][1] == 0.9


def test_dictionary_queue() -> None:
    """Spend the same two reviews elsewhere, preserving manifest tie order."""
    confidence = np.arange(10, dtype=float)
    confidence[1:4] = 1
    errors = np.isin(np.arange(10), [0, 1, 3])
    covered = np.arange(10) == 0
    assert residual_review(confidence, errors, covered)["20"] == dict(
        original_tp=2, original_disputed_tp=1, reviewed=2, residual_tp=1, remaining_errors=1,
    )


def test_disagreement_sensitivity() -> None:
    """Keep ties untouched and apply each candidate to all its rows for both decoders."""
    index = dict(salt="s", options={token("s", k): ["A,B", "C"] for k in "xy"})
    train = pd.DataFrame(dict(cod_key=list("xyy"), label=["B,A", "C", "A,B"]))
    hold = pd.DataFrame(dict(cod_key=list("xxyz")))
    ab, c, other = map(frozenset, ("AB", "C", "D"))
    predictions = dict(ordinary=[ab, ab, c, other], B2=[c, c, c, other])
    report = sensitivity(index, train, hold, ",", predictions, [ab, c, ab, other])
    assert report["active_rows"] == 3 and report["train_mode_changed"] == 1
    assert report["train_mode_rows"] == 2 and report["train_mode_keys"] == 1
    ordinary = report["methods"]["ordinary"]
    assert ordinary["min_correct"] == 1 and ordinary["max_correct"] == 4
    assert ordinary["train_mode_correct"] == 3 and ordinary["errors_on_disputes"] == 2
    b2 = report["methods"]["B2"]
    assert b2["min_delta_vs_ordinary"] == -2 and b2["max_delta_vs_ordinary"] == 2
    assert b2["train_mode_correct"] == 1 and b2["lost"] == 1


def test_batched_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that grouping equally sized sibling sets preserves the entire search."""
    codes = ["A00.000", "A00.001", "B01.000", "B02.000", "B03.000"]
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: codes)
    with torch.random.fork_rng(devices=[]), torch.inference_mode(), threadpool_limits(limits=1):
        searches = []
        for batch in (False, True):
            torch.manual_seed(777)
            model, tokenizer = local_components()
            configure_decoder(Config(icd10h_decoder_mode="hierarchy"), model, tokenizer, batch_mask=batch)
            inputs = tokenizer(["x", "A B"], padding=True, return_token_type_ids=False, return_tensors="pt")
            searches.append(search(model.eval(), inputs, 16))
        assert searches[0] == searches[1]


def test_interim_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never infer an interim checkpoint from a directory or accept another run's state."""
    monkeypatch.setattr("experiments.frontier_archive_hierarchy.check_contracts", lambda *_: None)
    pub = tmp_path / "publication"
    pub.mkdir()
    (pub / "contract.json").write_text("{}")
    checkpoint = tmp_path / "finetune/checkpoint-42"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"fixture")
    (checkpoint / "tokenizer_config.json").write_text('{"icd10h_decoder_sha256":"test"}')
    state = dict(global_step=42, best_global_step=42, epoch=1, best_model_checkpoint=str(checkpoint))
    path = checkpoint / "trainer_state.json"
    path.write_text(json.dumps(state))
    with pytest.raises(FileNotFoundError):
        selected(tmp_path, "amsterdam", tmp_path)
    assert selected(tmp_path, "amsterdam", tmp_path, 42)[1]["interim_step"] == 42
    path.write_text(json.dumps(state | {"best_global_step": 41}))
    with pytest.raises(ValueError, match="validation-best"):
        selected(tmp_path, "amsterdam", tmp_path, 42)


def test_paired_coding() -> None:
    """Count gained and lost whole records separately from per-code micro F1."""
    truth = list(map(frozenset, ["AB", "C", "D"]))
    pred = dict(ordinary=list(map(frozenset, ["A", "C", "D"])), greedy=list(map(frozenset, ["AB", "A", "D"])))
    result = coding_metrics(pred, truth, {"multi": np.array([True, False, False])})
    assert result["greedy"]["gained"] == result["greedy"]["lost"] == 1
    assert result["ordinary"]["correct"] == 2
    assert result["greedy"]["correct_by_slice"]["multi"] == 1
    assert result["greedy"]["micro_f1"] == pytest.approx(0.75)


def test_global_budget_and_slices() -> None:
    """Keep global cutoffs when measuring familiar and unfamiliar descriptions."""
    row = np.arange(21)
    errors = (row == 0) | (row >= 18)
    scores = {"C1b": row, "decoder": -row, "history": np.ones(21)}
    result = breakdown(scores, errors, {"train": row < 17, "unseen": row >= 17})
    assert result["C1b"]["5"]["tp"] == 1
    assert result["history"]["5"]["random_tie_caught"] == pytest.approx(8 / 21)
    assert result["decoder"]["5"]["slices"]["unseen"] == {"reviewed": 2, "caught": 2}
    for values in result.values():
        for pct, count in zip(("5", "10", "20"), (2, 3, 5), strict=True):
            point = values[pct]
            assert point["tp"] + point["fp"] == count
            assert point["tp"] + point["fn"] == errors.sum()
            assert sum(s["caught"] for s in point["slices"].values()) == point["tp"]
            assert point["unique_vs_c1b"] - point["missed_vs_c1b"] == point["tp"] - result["C1b"][pct]["tp"]


def test_archive_rankers_share_predictions_and_exclude_holdout_labels() -> None:
    """Unlabeled holdout inputs suffice for both scores. Reject cache or emission mismatches."""
    cfg = Config(training_input=["cod"])
    identity = {"codec": "test"}
    texts = [f"word{i}" for i in range(80)]
    val = pd.DataFrame(dict(text=texts, cod_key=texts, label=["A", "B"] * 40, prediction="A",
                            source_id="donor", record_id=texts))
    hold = pd.DataFrame(dict(text=["other", "other", "second"], prediction="A"))

    def bundle(values: list[str]) -> dict:
        """Create a two-answer candidate set for each distinct synthetic text."""
        requests = [
            dict(text=t, key=t, ordinary=["A"], base=2, pool=[["A"], ["B"]], hierarchy=[-0.7, -1.2],
                 confidence=-0.4, features=[[1], [2]])
            for t in values
        ]
        return dict(evidence=dict(ordinary_weights="ordinary", **identity), requests=requests)

    data = dict(identity=identity, validation=bundle(texts), holdout=bundle(["other", "second"]))
    with threadpool_limits(limits=1):
        scores = hierarchy_scores(
            cfg, "ordinary", data, identity, val, hold, np.arange(80)[:, None], np.zeros((3, 1)), np.ones(80),
        )
    assert set(scores) == {"B2", "C1d"}
    for score in scores.values():
        assert score.shape == (3,) and np.isfinite(score).all() and score[0] == score[1]
    with pytest.raises(ValueError, match="lineage"):
        aligned(hold, cfg, data["holdout"], "other-model", identity)
    with pytest.raises(ValueError, match="Unpaired"):
        aligned(hold.assign(prediction="B"), cfg, data["holdout"], "ordinary", identity)
