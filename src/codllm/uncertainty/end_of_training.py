"""End-of-training pass: regenerate test, compute uncertainty, log RC curves to W&B.

Designed to run after `Trainer.evaluate(eval_dataset=test_ds)` so the
training-time eval metrics and the uncertainty pass agree on which model
checkpoint is being scored. Produces three downstream-ready artifacts:

  * predictions.jsonl - one row per test record with prediction + 5 signals
  * test_rows.parquet - the exact test split used (text / label / source_id)
  * rc_curves.json    - per-signal, per-metric coverage points

The row-level files stay private. W&B receives aggregate curves and temperature statistics.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from codllm.config import Config
from codllm.evaluation.artifacts import write_json, write_parquet
from codllm.uncertainty.calibration import (
    TemperatureFit,
    fit_temperature_on_val,
    log_temperature_to_wandb,
    write_temperature_json,
)
from codllm.uncertainty.rc_curve import (
    DEFAULT_COVERAGES,
    UNCERTAINTY_SIGNAL_DIRECTION,
    UNCERTAINTY_SIGNAL_NAMES,
    RcCurvePoint,
    accuracy_metric,
    compute_rc_curve_by_coverage,
    sample_f1_metric,
)
from codllm.uncertainty.signals import (
    UncertaintySignals,
    compute_batch_signals,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers (testable without a real model / W&B run)
# ---------------------------------------------------------------------------


def _split_codes(text: str, separator: str) -> set[str]:
    """Split a decoded label/prediction string into a normalized code set."""
    if not text:
        return set()
    if not separator:
        return {text.strip()} if text.strip() else set()
    return {token.strip() for token in text.split(separator) if token.strip()}


def _build_record_row(
    *,
    idx: int,
    source_text: str,
    gold: str,
    source_id: str,
    signals: UncertaintySignals,
    label_separator: str,
) -> dict[str, Any]:
    """Build one JSONL record from a generated prediction and gold label."""
    predicted_codes = _split_codes(signals.prediction, label_separator)
    gold_codes = _split_codes(gold, label_separator)
    correct = signals.prediction.strip() == gold.strip()
    exact_match = predicted_codes == gold_codes
    return {
        "idx": int(idx),
        "source_id": str(source_id),
        "source": str(source_text),
        "gold": str(gold),
        "prediction": signals.prediction,
        "correct": bool(correct),
        "exact_match": bool(exact_match),
        "n_tokens": int(signals.n_tokens),
        "sum_logprob": float(signals.sum_logprob),
        "mean_logprob": float(signals.mean_logprob),
        "min_logprob": float(signals.min_logprob),
        "mean_entropy": float(signals.mean_entropy),
        "first_token_entropy": float(signals.first_token_entropy),
    }


def _records_to_metric_inputs(
    records: list[dict[str, Any]],
    label_separator: str,
) -> dict[str, list[Any]]:
    """Pre-compute per-record inputs for the supported RC-curve metrics."""
    accuracies = [bool(r["correct"]) for r in records]
    exact_matches = [bool(r["exact_match"]) for r in records]
    sample_pairs = [
        (
            _split_codes(r["prediction"], label_separator),
            _split_codes(r["gold"], label_separator),
        )
        for r in records
    ]
    return {
        "accuracy": accuracies,
        "exact_match": exact_matches,
        "sample_f1": sample_pairs,
    }


_METRIC_FN_REGISTRY = {
    "accuracy": accuracy_metric,
    "exact_match": accuracy_metric,
    "sample_f1": sample_f1_metric,
}


def compute_all_rc_curves(
    records: list[dict[str, Any]],
    *,
    label_separator: str,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> dict[str, dict[str, list[RcCurvePoint]]]:
    """Build the full {metric_name: {signal_name: [RcCurvePoint, ...]}} table."""
    metric_inputs = _records_to_metric_inputs(records, label_separator)
    curves: dict[str, dict[str, list[RcCurvePoint]]] = {
        metric_name: {} for metric_name in metric_inputs
    }
    for signal_name in UNCERTAINTY_SIGNAL_NAMES:
        raw_scores = [float(r[signal_name]) for r in records]
        direction = UNCERTAINTY_SIGNAL_DIRECTION[signal_name]
        for metric_name, inputs in metric_inputs.items():
            metric_fn = _METRIC_FN_REGISTRY[metric_name]
            curves[metric_name][signal_name] = compute_rc_curve_by_coverage(
                raw_scores,
                inputs,
                metric_fn=metric_fn,
                direction=direction,
                coverages=coverages,
            )
    return curves


def _rc_curves_to_serializable(
    curves: Mapping[str, Mapping[str, list[RcCurvePoint]]],
) -> dict[str, dict[str, list[dict[str, float]]]]:
    """Convert the curve table to plain dicts for JSON serialization."""
    payload: dict[str, dict[str, list[dict[str, float]]]] = {}
    for metric_name, by_signal in curves.items():
        payload[metric_name] = {}
        for signal_name, points in by_signal.items():
            payload[metric_name][signal_name] = [asdict(point) for point in points]
    return payload


# ---------------------------------------------------------------------------
# I/O + W&B side effects
# ---------------------------------------------------------------------------


def write_predictions_jsonl(records: Iterable[dict[str, Any]], path: Path) -> Path:
    """Write per-record JSONL with predictions + uncertainty signals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("x", encoding="utf-8") as handle:
            for record in records:
                handle.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
        temporary.chmod(0o600)
        temporary.replace(path)
    return path


def write_test_rows_parquet(test_df: pd.DataFrame, path: Path) -> Path:
    """Persist the exact test split rows used for end-of-training evaluation."""
    write_parquet(path, test_df)
    return path


def write_rc_curves_json(
    curves: Mapping[str, Mapping[str, list[RcCurvePoint]]],
    path: Path,
) -> Path:
    """Persist the full RC-curve table for offline plotting."""
    write_json(path, _rc_curves_to_serializable(curves))
    return path


def _active_wandb() -> Any | None:
    """Return the active W&B module when a run is initialized, else None."""
    if os.getenv("WANDB_MODE") == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        return None
    if getattr(wandb, "run", None) is None:
        return None
    return wandb


def _log_rc_curves_to_wandb(
    curves: Mapping[str, Mapping[str, list[RcCurvePoint]]],
    *,
    namespace: str = "uncertainty",
) -> None:
    """Log RC curves as W&B tables and overlaid line plots, when W&B is active."""
    wandb = _active_wandb()
    if wandb is None:
        return

    payload: dict[str, Any] = {}
    flat_rows: list[list[Any]] = []
    for metric_name, by_signal in curves.items():
        coverage_axis: list[float] = []
        per_signal_values: dict[str, list[float]] = {}
        for signal_name, points in by_signal.items():
            per_signal_values[signal_name] = []
            for point in points:
                if not coverage_axis or len(coverage_axis) < len(points):
                    coverage_axis.append(float(point.coverage))
                per_signal_values[signal_name].append(float(point.metric_value))
                flat_rows.append(
                    [
                        metric_name,
                        signal_name,
                        float(point.coverage),
                        float(point.threshold),
                        int(point.n_kept),
                        float(point.metric_value),
                    ]
                )

        if coverage_axis and per_signal_values:
            ordered_signals = sorted(per_signal_values.keys())
            payload[f"{namespace}/rc_curve/{metric_name}"] = wandb.plot.line_series(
                xs=coverage_axis,
                ys=[per_signal_values[name] for name in ordered_signals],
                keys=list(ordered_signals),
                title=f"Risk-coverage: {metric_name}",
                xname="coverage",
            )

    flat_table = wandb.Table(
        columns=[
            "metric",
            "signal",
            "coverage",
            "threshold",
            "n_kept",
            "value",
        ],
        data=flat_rows,
    )
    payload[f"{namespace}/rc_curve_table"] = flat_table

    if payload:
        wandb.log(payload)


def _log_artifacts_to_wandb(
    *,
    artifact_name: str,
    file_paths: list[Path],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Bundle the produced files into one W&B artifact, when W&B is active."""
    wandb = _active_wandb()
    if wandb is None:
        return
    artifact = wandb.Artifact(
        name=artifact_name,
        type="evaluation_outputs",
        metadata=dict(metadata or {}),
    )
    for path in file_paths:
        if path.exists():
            artifact.add_file(str(path), name=path.name)
    wandb.log_artifact(artifact)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_end_of_training_uncertainty(
    cfg: Config,
    model: Any,
    tokenizer: Any,
    test_df: pd.DataFrame,
    *,
    run_dir: Path,
    val_df: pd.DataFrame | None = None,
    device: str | None = None,
    log_every: int = 50,
    temperature_max_records: int | None = None,
) -> dict[str, Any] | None:
    """Score the test split with output_scores, save artifacts, log RC curves.

    Returns a summary dict with the artifact paths and curve payload, or None
    when the test split is empty. Skipped silently when ``model`` does not
    support generation (e.g. sequence-classification path).
    """
    if test_df is None or len(test_df) == 0:
        return None
    if not hasattr(model, "generate"):
        logger.info("Skipping uncertainty pass: model does not support .generate().")
        return None

    text_column = cfg.dataset_text_column
    label_column = cfg.dataset_label_column
    if text_column not in test_df.columns or label_column not in test_df.columns:
        logger.warning(
            "Skipping uncertainty pass: missing %r or %r columns in test split.",
            text_column,
            label_column,
        )
        return None

    resolved_device = device or _resolve_device_from_model(model)
    max_new_tokens = cfg.resolved_max_target_length()
    label_separator = cfg.label_separator

    temperature_fit: TemperatureFit | None = None
    temperature_path: Path | None = None
    if val_df is not None and len(val_df) > 0:
        temperature_fit = fit_temperature_on_val(
            model,
            tokenizer,
            val_df,
            device=resolved_device,
            max_source_length=cfg.max_source_length,
            max_target_length=max_new_tokens,
            text_column=text_column,
            label_column=label_column,
            max_records=cfg.uncertainty_temperature_max_records
            if temperature_max_records is None
            else temperature_max_records,
            batch_size=cfg.per_device_eval_batch_size,
            seed=cfg.resolved_data_seed(),
        )
        if temperature_fit is None:
            raise ValueError(
                "The supplied validation set produced no temperature calibration fit."
            )
    t_start = time.time()
    records: list[dict[str, Any]] = []
    total = len(test_df)
    temperature = temperature_fit.temperature if temperature_fit is not None else 1.0
    batch_size = cfg.per_device_eval_batch_size
    if batch_size < 1:
        raise ValueError("Uncertainty evaluation batch size must be positive.")
    columns = [
        text_column,
        label_column,
        *(k for k in ("source_id", "row_uid", "record_id") if k in test_df),
    ]
    for start in range(0, total, batch_size):
        batch = (
            test_df.iloc[start : start + batch_size][columns]
            .astype("string")
            .fillna("")
        )
        texts = batch[text_column].astype(str).tolist()
        scored = compute_batch_signals(
            model,
            tokenizer,
            texts,
            device=resolved_device,
            max_source_length=cfg.max_source_length,
            max_new_tokens=max_new_tokens,
            temperatures=(temperature,),
        )[temperature]
        for text, row, signals in zip(
            texts, batch.to_dict("records"), scored, strict=True
        ):
            entry = _build_record_row(
                idx=len(records),
                source_text=text,
                gold=str(row[label_column]),
                source_id=str(row.get("source_id", "")),
                signals=signals,
                label_separator=label_separator,
            )
            for key in ("row_uid", "record_id"):
                if key in row:
                    entry[key] = str(row[key])
            records.append(entry)
        if log_every > 0 and start // log_every < len(records) // log_every:
            elapsed = time.time() - t_start
            rate = len(records) / max(elapsed, 1e-6)
            logger.info(
                "uncertainty pass %d/%d  rate=%.1f rec/s",
                len(records),
                total,
                rate,
            )

    run_dir = Path(run_dir)
    predictions_path = write_predictions_jsonl(records, run_dir / "predictions.jsonl")
    test_rows_path = write_test_rows_parquet(test_df, run_dir / "test_rows.parquet")

    curves = compute_all_rc_curves(records, label_separator=label_separator)
    rc_curves_path = write_rc_curves_json(curves, run_dir / "rc_curves.json")
    if temperature_fit is not None:
        temperature_path = write_temperature_json(
            temperature_fit, run_dir / "temperature.json"
        )
    artifact_files = [rc_curves_path]
    if temperature_path is not None:
        artifact_files.append(temperature_path)
    try:
        if temperature_fit is not None:
            log_temperature_to_wandb(temperature_fit)
        _log_rc_curves_to_wandb(curves)
        _log_artifacts_to_wandb(
            artifact_name="end_of_training_eval",
            file_paths=artifact_files,
            metadata={
                "n_records": len(records),
                "max_new_tokens": int(max_new_tokens),
                "label_separator": label_separator,
                "temperature": temperature_fit.temperature
                if temperature_fit is not None
                else None,
            },
        )
    except Exception as exc:  # noqa: BLE001 - telemetry is optional after local files are complete
        logger.warning(
            "Uncertainty results saved locally; W&B telemetry failed: %r", exc
        )

    return {
        "n_records": len(records),
        "temperature_applied": temperature_fit is not None,
        "predictions_path": str(predictions_path),
        "test_rows_path": str(test_rows_path),
        "rc_curves_path": str(rc_curves_path),
        "temperature_path": (
            str(temperature_path) if temperature_path is not None else None
        ),
        "temperature": (
            float(temperature_fit.temperature) if temperature_fit is not None else None
        ),
        "rc_curves": _rc_curves_to_serializable(curves),
    }


def _resolve_device_from_model(model: Any) -> str:
    """Return a device string suitable for `tokenizer(...).to(device)`.

    Falls back to CPU when the model has no parameters (StopIteration) or no
    ``parameters`` attribute at all (AttributeError, e.g. test stubs).
    """
    try:
        return str(next(model.parameters()).device)
    except (StopIteration, AttributeError):
        return "cpu"
