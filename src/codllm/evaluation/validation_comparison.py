"""Pair selected greedy validation predictions from matched fresh training runs."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from codllm.evaluation.artifacts import write_json
from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import read_selected
from codllm.evaluation.scoring import description_metrics


def _load(run: Path, reference: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Check selected content, validation scope and the original row identities."""
    pub = run / "publication"
    manifest = json.loads((pub / "contract.json").read_text())["manifests"]["val"]
    predictions, meta = read_selected(pub / "predictions/val/selected.json")
    frame = align_predictions(predictions, reference)
    if meta["identity"]["scope"] != "val" or len(frame) != manifest["rows"]:
        raise ValueError("Expected complete selected validation predictions.")
    if reference is not None and not frame.language.equals(reference.language):
        raise ValueError("Paired validation languages differ.")
    metrics = dict(meta["recorded_metrics"])
    metrics.update(description_metrics(frame.to_dict("records")))
    keys = (
        "accuracy", "description_exact_match", "description_count", "macro_f1", "source_mean_macro_f1_ref",
        "micro_f1", "sample_f1", "single_cod_accuracy", "multi_cod_accuracy", "chapter_block_accuracy",
    )
    return frame, {
        "manifest": manifest,
        "checkpoint": Path(meta["identity"]["best_model_checkpoint"]).name,
        "selected_sha256": meta["selected_sha256"],
        "metrics": {k: metrics[f"pub_v1_{k}"] for k in keys},
    }


def compare_validation(run: Path, baselines: list[Path]) -> None:
    """Save aggregate paired outcomes only after every requested baseline passes alignment."""
    frame, selected = _load(run)
    exact = frame.predictions == frame.labels
    results = []
    for baseline in baselines:
        other, evidence = _load(baseline, frame)
        if selected["manifest"] != evidence["manifest"]:
            raise ValueError("Frozen validation manifests differ.")
        was_exact = other.predictions == other.labels
        results.append({
            "baseline": evidence,
            "changed": int((frame.predictions != other.predictions).sum()),
            "gains": int((exact & ~was_exact).sum()),
            "losses": int((was_exact & ~exact).sum()),
            "delta": {
                k: v - evidence["metrics"][k] for k, v in selected["metrics"].items() if k != "description_count"
            },
        })
    output = run / "publication/validation_comparison.json"
    if output.exists():
        raise FileExistsError(output)
    write_json(output, {"selected": selected, "comparisons": results})
