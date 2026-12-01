"""Fit, calibrate and persist a checkpoint-specific exact-set correctness estimator."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from codllm.config import Config
from codllm.evaluation import provenance
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.splitting import linked_groups
from codllm.inference import decoding
from codllm.uncertainty import correctness_features, end_of_training
from codllm.uncertainty.correctness_features import (
    DECODER_FEATURES,
    HISTORY_FEATURES,
    HistoryIndex,
    exact_set_targets,
    feature_frame,
    model_phrases,
)

_COLUMNS = {
    "decoder": DECODER_FEATURES,
    "history": HISTORY_FEATURES,
    "combined": DECODER_FEATURES + HISTORY_FEATURES,
    "boosted": DECODER_FEATURES + HISTORY_FEATURES,
}
_BUNDLE_VERSION = 2


def estimator_implementation() -> dict[str, str]:
    """Fingerprint the estimator and the project code that derives its inputs from raw emissions and text."""
    paths = [
        Path(__file__),
        *(
            Path(module.__file__)
            for module in (correctness_features, provenance, decoding, end_of_training)
        ),
    ]
    return {path.name: file_sha256(path) for path in paths}


def _validate_donors(
    original: pd.DataFrame, validation: pd.DataFrame, cfg: Config
) -> None:
    """Reject duplicate records, archive contamination and broken original partition boundaries."""
    for frame in (original, validation):
        labels = frame["row_uid"]
        if labels.isna().any() or labels.eq("").any() or not labels.is_unique:
            raise ValueError(
                "Expected distinct nonempty row identities in each donor partition."
            )
        if frame["source_id"].fillna("").eq("").any():
            raise ValueError("Every donor record requires a source identity.")
        if cfg.hold_out_dataset and frame["source_id"].eq(cfg.hold_out_dataset).any():
            raise ValueError("The held-out archive occurs in detector development.")
    for key in ("row_uid", "cod_key"):
        if set(validation[key].dropna()).intersection(original[key].dropna()) - {""}:
            raise ValueError(
                f"Original training and detector development overlap on {key}."
            )
    keys = ["source_id", "record_id"]
    records = pd.MultiIndex.from_frame(
        validation.loc[validation["record_id"].fillna("").ne(""), keys]
    )
    if (
        pd.MultiIndex.from_frame(
            original.loc[original["record_id"].fillna("").ne(""), keys]
        )
        .isin(records)
        .any()
    ):
        raise ValueError(
            "A linked source-record group crosses the original partition boundary."
        )


def _partition(
    frame: pd.DataFrame, cfg: Config, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Assign whole COD/record groups, balancing original row counts separately for each source."""
    ordered = frame.sort_values("row_uid")
    groups = linked_groups(ordered, by_cod=True)
    processed = model_phrases(ordered, cfg)
    if not np.array_equal(processed.to_numpy(), ordered["cod_key"].to_numpy()):
        # Cleaning can collapse distinct archival CODs into an identical decoder input.
        bridge = pd.DataFrame(
            {"source_id": "", "record_id": groups, "cod_key": processed.to_numpy()}
        )
        groups = linked_groups(bridge, by_cod=True)
    sizes = pd.crosstab(groups, ordered["source_id"].to_numpy())
    if len(sizes) < 3:
        raise ValueError(
            "Correctness estimation requires at least three independent donor groups."
        )
    matrix = sizes.to_numpy()
    totals = matrix.sum(axis=0)
    targets = np.array([0.6, 0.2, 0.2])[:, None] * totals
    counts = np.zeros_like(targets)
    order = np.lexsort(
        (np.random.default_rng(seed).random(len(sizes)), -matrix.sum(axis=1))
    )
    assignment = np.empty(len(sizes), dtype=int)
    for pos, index in enumerate(order):
        size = matrix[index]
        empty = np.flatnonzero(counts.sum(axis=1) == 0)
        candidates = empty if len(empty) == len(order) - pos else np.arange(3)
        delta = (
            (2 * (counts[candidates] - targets[candidates]) + size) * size / totals
        ).sum(axis=1)
        chosen = candidates[np.argmin(delta)]
        counts[chosen] += size
        assignment[index] = chosen
    by_group = pd.Series(assignment, index=sizes.index)
    positions = pd.Index(ordered["row_uid"]).get_indexer(frame["row_uid"])
    memberships = by_group.loc[groups].to_numpy()[positions]
    return np.array(["fit", "calibration", "threshold"])[memberships], groups[positions]


def review_cutoff(development_confidence: np.ndarray) -> float:
    """Review scores strictly below this cutoff, keeping whole ties within a 20% donor budget."""
    budget = len(development_confidence) // 5
    return float(np.partition(development_confidence, budget)[budget])


def atc_cutoff(calibration_confidence: np.ndarray, correct: np.ndarray) -> float:
    """Choose inclusive acceptance nearest the calibration correct count, preferring fewer accepts on ties."""
    levels, counts = np.unique(calibration_confidence, return_counts=True)
    accepted = np.r_[0, np.cumsum(counts[::-1])]
    index = int(np.argmin(np.abs(accepted - correct.sum())))
    if index:
        return float(levels[-index])
    with np.errstate(over="ignore"):
        return float(np.nextafter(float(levels[-1]), np.inf))


@dataclass
class CorrectnessEstimator:
    """Learned correctness probabilities and private evidence for their frozen coder."""

    identity: dict[str, Any]
    input_settings: dict[str, Any]
    history: HistoryIndex
    models: dict[
        str, tuple[Pipeline | HistGradientBoostingClassifier, LogisticRegression]
    ]
    thresholds: dict[str, float]
    atc_thresholds: dict[str, float]
    development_accuracy: float
    split_summary: dict[str, dict[str, Any]]
    _membership: pd.Series

    @classmethod
    def fit(
        cls,
        original_train: pd.DataFrame,
        validation: pd.DataFrame,
        cfg: Config,
        identity: dict[str, Any],
        *,
        seed: int = 777,
    ) -> CorrectnessEstimator:
        """Fit each predictor on donor fit groups and its sigmoid on separate calibration groups."""
        if not identity:
            raise ValueError(
                "A detector requires a frozen checkpoint and scoring identity."
            )
        _validate_donors(original_train, validation, cfg)
        outcomes = exact_set_targets(validation, cfg)
        memberships, groups = _partition(validation, cfg, seed)
        fitting, calibration, threshold = (
            memberships == name for name in ("fit", "calibration", "threshold")
        )
        for mask, part in ((fitting, "fit"), (calibration, "calibration")):
            if len(np.unique(outcomes[mask])) < 2:
                raise ValueError(
                    f"The {part} partition needs both correct and incorrect reference outcomes."
                )
        history = HistoryIndex.fit(original_train, cfg)
        features = feature_frame(validation, cfg, history)
        development_accuracy = float(np.mean(outcomes[calibration]))
        models, thresholds, atc_thresholds = {}, {}, {}
        for name, columns in _COLUMNS.items():
            x = features.loc[:, list(columns)].to_numpy(dtype=float)
            estimator = (
                HistGradientBoostingClassifier(
                    max_depth=3, early_stopping=False, random_state=seed
                )
                if name == "boosted"
                else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            )
            estimator.fit(x[fitting], outcomes[fitting])
            raw = estimator.decision_function(x)[:, None]
            sigmoid = LogisticRegression(max_iter=500).fit(
                raw[calibration], outcomes[calibration]
            )
            probabilities = sigmoid.predict_proba(raw)[:, 1]
            thresholds[name] = review_cutoff(probabilities[threshold])
            atc_thresholds[name] = atc_cutoff(
                probabilities[calibration], outcomes[calibration]
            )
            models[name] = (estimator, sigmoid)
        summary = pd.DataFrame(
            {
                "partition": memberships,
                "source": validation["source_id"].to_numpy(),
                "group": groups,
                "error": ~outcomes,
            }
        )
        split_summary = {}
        for part, rows in summary.groupby("partition"):
            per_source = rows.groupby("source").agg(
                rows=("group", "size"),
                groups=("group", "nunique"),
                errors=("error", "sum"),
            )
            split_summary[part] = {
                "rows": len(rows),
                "groups": int(rows["group"].nunique()),
                "errors": int(rows["error"].sum()),
                "sources": per_source.to_dict("index"),
            }
        input_settings = {
            key: getattr(cfg, key)
            for key in (
                "dataset_text_column",
                "label_separator",
                "training_input",
                "text_field_separator",
                "input_field_prefixes",
            )
        }
        return cls(
            json.loads(json.dumps(identity, allow_nan=False)),
            json.loads(json.dumps(input_settings, allow_nan=False)),
            history,
            models,
            thresholds,
            atc_thresholds,
            development_accuracy,
            split_summary,
            pd.Series(memberships, index=validation["row_uid"]),
        )

    def development_partitions(self, frame: pd.DataFrame) -> pd.Series:
        """Restore the saved group assignment for donor rows in any order."""
        selected = frame["row_uid"].map(self._membership)
        if selected.isna().any():
            raise ValueError("Unrecognized detector development row identity.")
        return selected

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return reference-free, calibrated probabilities in the original row order."""
        if frame.empty:
            return pd.DataFrame(index=frame.index, columns=list(_COLUMNS), dtype=float)
        features = feature_frame(frame, Config(**self.input_settings), self.history)
        predictions = {}
        for name, (estimator, sigmoid) in self.models.items():
            x = features.loc[:, list(_COLUMNS[name])].to_numpy(dtype=float)
            predictions[name] = sigmoid.predict_proba(
                estimator.decision_function(x)[:, None]
            )[:, 1]
        return pd.DataFrame(predictions, index=frame.index)

    def save(self, path: Path) -> None:
        """Atomically publish a new, owner-private detector bundle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
            with zipfile.ZipFile(temp, "w") as archive:
                with archive.open("model.joblib", "w", force_zip64=True) as data:
                    joblib.dump(self, data, compress=3)
                with archive.open("model.joblib") as data:
                    sha256 = hashlib.file_digest(data, "sha256").hexdigest()
                archive.writestr(
                    "manifest.json",
                    json.dumps(
                        {
                            "version": _BUNDLE_VERSION,
                            "identity": self.identity,
                            "implementation": estimator_implementation(),
                            "features": list(_COLUMNS["combined"]),
                            "sklearn": sklearn.__version__,
                            "sha256": sha256,
                        },
                        allow_nan=False,
                    ),
                )
            temp.flush()
            os.link(temp.name, path)

    @classmethod
    def load(
        cls, path: Path, expected_identity: dict[str, Any]
    ) -> CorrectnessEstimator:
        """Verify and load a trusted private bundle for the requested coder and inference settings."""
        if not expected_identity:
            raise ValueError("Supply the expected checkpoint and scoring identity.")
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("manifest.json"))
            if (
                meta["version"] != _BUNDLE_VERSION
                or meta["features"] != list(_COLUMNS["combined"])
                or meta["sklearn"] != sklearn.__version__
            ):
                raise ValueError("Incompatible correctness model or feature schema.")
            if meta.get("implementation") != estimator_implementation():
                raise ValueError(
                    "Correctness estimator or feature implementation differs from the frozen bundle."
                )
            if any(
                k not in meta["identity"] or meta["identity"][k] != v
                for k, v in expected_identity.items()
            ):
                raise ValueError(
                    "Correctness artifact identity differs from requested scoring identity."
                )
            with archive.open("model.joblib") as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError("Changed correctness estimator bytes.")
                data.seek(0)
                result = joblib.load(data)
        if not isinstance(result, cls) or result.identity != meta["identity"]:
            raise ValueError(
                "Stored correctness estimator identity differs from its manifest."
            )
        return result
