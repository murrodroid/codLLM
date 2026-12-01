"""CPU tests for the historical evidence and whole-code-set correctness model."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from codllm.config import Config
from codllm.uncertainty.comparison import comparison_report
from codllm.uncertainty.correctness import CorrectnessEstimator, exact_set_targets
from codllm.uncertainty.correctness_features import HistoryIndex
from codllm.uncertainty.rc_curve import UNCERTAINTY_SIGNAL_NAMES


def _records(texts: list[str], labels: list[str], source: str) -> pd.DataFrame:
    """Make distinct archival rows while preserving repeated historical phrases."""
    return pd.DataFrame(
        {
            "text": texts,
            "label": labels,
            "cod_key": [v.casefold() for v in texts],
            "source_id": source,
            "record_id": [str(i) for i in range(len(texts))],
            "row_uid": [f"{source}-{i}" for i in range(len(texts))],
        }
    )


def _data() -> tuple[pd.DataFrame, pd.DataFrame, Config]:
    """Build validation groups containing both right and wrong reference outcomes."""
    cfg = Config(label_separator="|", hold_out_dataset="external")
    historical = _records(
        ["fever", "FEVER", "fever", "palsy"],
        ["A00.000", "A00.000|B00.000", "A00.000|B00.000", "C00.000"],
        "history",
    )
    validation = _records(
        [f"fever {i}" for i in range(25) for _ in range(2)],
        ["A00.000", "B00.000"] * 25,
        "donor",
    )
    validation["source_id"] = ["source-a", "source-b"] * 25
    validation["prediction"] = "A00.000"
    validation["n_tokens"] = 4
    for column in UNCERTAINTY_SIGNAL_NAMES:
        validation[column] = np.repeat(np.linspace(-1, 0, 25), 2)
    return historical, validation, cfg


def test_history_votes_and_exact_query_exclusion() -> None:
    """One historical phrase casts one weighted vote using its original label distribution."""
    history, _, cfg = _data()
    index = HistoryIndex.fit(history, cfg)
    evidence = index.features(
        pd.Series(["fevers", "FEVER", "雪", "fevers"]), pd.Series(["A00.000"] * 4)
    )
    assert evidence.iloc[0]["predicted_set_support"] == pytest.approx(1 / 3)
    assert evidence.iloc[0]["weakest_code_support"] == pytest.approx(1)
    assert evidence.iloc[0]["omitted_code_support"] == pytest.approx(2 / 3)
    assert evidence.iloc[1]["neighbor_count"] == 0
    assert evidence.iloc[2]["no_neighbors"] == 1
    np.testing.assert_array_equal(evidence.iloc[0], evidence.iloc[3])
    assert index.label_counts["A00.000"] == 3


def test_targets_keep_malformed_codes_and_reject_missing_gold() -> None:
    """A raw extra token remains a false positive, while ordering and duplicates disappear."""
    cfg = Config(label_separator="|")
    frame = pd.DataFrame(
        {
            "prediction": ["B00.000|A00.000|A00.000", "A00.000|junk", ""],
            "label": ["A00.000|B00.000", "A00.000", "A00.000"],
        }
    )
    assert exact_set_targets(frame, cfg).tolist() == [True, False, False]
    with pytest.raises(ValueError, match="reference"):
        exact_set_targets(frame.assign(label=None), cfg)


def test_fit_inference_and_private_roundtrip(tmp_path: Path) -> None:
    """Check disjoint connected groups, comparable ablations, row alignment and artifact integrity."""
    history, validation, cfg = _data()
    # Connect multiple COD groups through a repeated record ID.
    validation.loc[2, "record_id"] = validation.loc[0, "record_id"]
    # Two distinct transcription keys collapse into one processed phrase.
    validation.loc[4, "text"] = validation.loc[2, "text"]
    identity = {"checkpoint": "A", "generation": "G", "train_manifest": "T"}
    model = CorrectnessEstimator.fit(history, validation, cfg, identity)
    partition = model.development_partitions(validation)
    assert (
        partition.iloc[0] == partition.iloc[1] == partition.iloc[2] == partition.iloc[4]
    )
    assert set(partition) == {"fit", "calibration", "threshold"}
    assert set(model.thresholds) == set(model.atc_thresholds)
    assert (partition == "threshold").any()
    columns = ["text", "prediction", "n_tokens", *UNCERTAINTY_SIGNAL_NAMES]
    features = validation[columns].copy()
    features.loc[0, ["prediction", "n_tokens", *UNCERTAINTY_SIGNAL_NAMES]] = [
        "",
        0,
        *([np.inf] * 5),
    ]
    probabilities = model.predict(features)
    assert list(probabilities.columns) == ["decoder", "history", "combined", "boosted"]
    assert probabilities.index.equals(features.index)
    assert probabilities.apply(lambda s: s.between(0, 1).all()).all()
    pd.testing.assert_frame_equal(
        probabilities,
        model.predict(features.assign(cod_key="poison", label="poison", correct=False)),
    )
    assert model.predict(features.head(0)).empty
    artifact = tmp_path / "estimator"
    model.save(artifact)
    assert artifact.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        model.save(artifact)
    loaded = CorrectnessEstimator.load(artifact, {"checkpoint": "A", "generation": "G"})
    pd.testing.assert_frame_equal(loaded.predict(features), probabilities)
    donor = model.predict(validation)
    calibration = partition.eq("calibration")
    report = comparison_report(
        exact_set_targets(validation, cfg),
        dict(donor.items()),
        development_confidence=dict(donor[partition.eq("threshold")].items()),
        calibration_confidence=dict(donor[calibration].items()),
        calibration_correct=exact_set_targets(validation[calibration], cfg),
        groups=np.arange(len(validation)),
        references=(),
        replicates=0,
    )
    for name, result in report["methods"].items():
        assert loaded.thresholds[name] == result["fixed_threshold"]["threshold"]
        assert loaded.atc_thresholds[name] == result["forecast"]["atc_threshold"]
    with pytest.raises(ValueError, match="identity"):
        CorrectnessEstimator.load(artifact, {"checkpoint": "B"})
    with pytest.raises(ValueError, match="identity"):
        CorrectnessEstimator.load(artifact, {})
    damaged = tmp_path / "changed"
    with zipfile.ZipFile(artifact) as src, zipfile.ZipFile(damaged, "w") as dst:
        manifest = json.loads(src.read("manifest.json"))
        dst.writestr("manifest.json", json.dumps(manifest))
        dst.writestr("model.joblib", b"changed")
    with pytest.raises(ValueError, match="bytes"):
        CorrectnessEstimator.load(damaged, identity)
    stale = tmp_path / "stale-features"
    with zipfile.ZipFile(artifact) as src, zipfile.ZipFile(stale, "w") as dst:
        manifest = json.loads(src.read("manifest.json"))
        manifest.setdefault("implementation", {})["correctness_features.py"] = "0" * 64
        dst.writestr("manifest.json", json.dumps(manifest))
        dst.writestr("model.joblib", src.read("model.joblib"))
    with pytest.raises(ValueError, match="implementation"):
        CorrectnessEstimator.load(stale, {"checkpoint": "A", "generation": "G"})
    assert (
        model.development_partitions(validation.iloc[::-1]).tolist()
        == partition.iloc[::-1].tolist()
    )
    with pytest.raises(ValueError, match="held-out"):
        CorrectnessEstimator.fit(
            history.assign(source_id="external"), validation, cfg, identity
        )
    with pytest.raises(ValueError, match="group|overlap"):
        CorrectnessEstimator.fit(
            history.assign(cod_key=validation.cod_key.iloc[0]),
            validation,
            cfg,
            identity,
        )


def test_equal_similarity_boundary_and_unseen_code() -> None:
    """Keep the lexical first eight when more equally similar distinct phrases qualify."""
    cfg = Config(label_separator="|")
    labels = ["A00.000"] * 8 + ["B00.000"] * 2
    texts = [f"xyz{x}" for x in "abcdefghij"]
    rows = _records(texts, labels, "historical")
    index = HistoryIndex.fit(rows.iloc[::-1], cfg)
    evidence = index.features(pd.Series(["xyz", "xyz"]), pd.Series(["A00.000", "NEW"]))
    assert evidence.iloc[0]["neighbor_count"] == 8
    assert evidence.iloc[0]["predicted_set_support"] == pytest.approx(1.0)
    assert evidence.iloc[1]["unseen_predicted_code"] == 1
    assert evidence.iloc[1]["log_min_code_count"] == 0
    assert evidence.iloc[1]["omitted_code_support"] == pytest.approx(1.0)
    no_ngrams = HistoryIndex.fit(_records(["a"], ["B00.000"], "historical"), cfg)
    assert (
        no_ngrams.features(pd.Series(["a"]), pd.Series(["B00.000"]))[
            "no_neighbors"
        ].item()
        == 1
    )


def test_learns_predictive_evidence_with_frozen_donor_thresholds() -> None:
    """A learnable correctness signal separates right and wrong outputs on fresh inputs."""
    history, _, cfg = _data()
    right = np.arange(120) % 3 != 0
    rows = _records(
        [f"query {i}" for i in range(len(right))],
        np.where(right, "A00.000", "C00.000").tolist(),
        "donor",
    )
    rows["prediction"] = "A00.000"
    rows["n_tokens"] = 4
    for column in UNCERTAINTY_SIGNAL_NAMES:
        rows[column] = np.where(right, -0.02, -4.0)
    model = CorrectnessEstimator.fit(history, rows, cfg, {"checkpoint": "A"})
    p = model.predict(rows.assign(text="new patient phrase"))
    assert p.loc[right, "combined"].min() > p.loc[~right, "combined"].max()
    threshold = model.development_partitions(rows).eq("threshold")
    dev = model.predict(rows[threshold])
    assert all(
        (dev[name] < cutoff).mean() <= 0.2 for name, cutoff in model.thresholds.items()
    )
    with pytest.raises(ValueError, match="correct and incorrect"):
        CorrectnessEstimator.fit(
            history, rows.assign(label="A00.000"), cfg, {"checkpoint": "A"}
        )
