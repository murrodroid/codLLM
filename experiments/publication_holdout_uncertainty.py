"""Run the shared calibrated uncertainty pipeline on enhanced archive-holdout models."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from codllm.config import Config as TrainingConfig
from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import file_sha256, read_selected
from codllm.evaluation.cli import checkpoint_digest
from codllm.evaluation.provenance import content_digest
from codllm.evaluation.reference import cod_hash
from codllm.metrics import _chapter_block_codes, _micro_precision_recall_f1
from codllm.uncertainty import calibration, end_of_training, rc_curve, signals


@dataclass(frozen=True)
class Config:
    """Own offline inputs and plot sampling while reusing the production estimator."""

    evidence: Path = Path(
        "docs/publication/reference/source_transfer_pilot_results.json"
    )
    coverages: tuple[float, ...] = tuple(1 - percent / 100 for percent in range(96))


def block_micro_f1(pairs: Sequence[tuple[set[str], set[str]]]) -> float:
    """Use the published micro-F1 calculation on already collapsed block-code sets."""
    return _micro_precision_recall_f1(
        [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    )["micro_f1"]


def load_pilot_inputs(
    run: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, TrainingConfig, dict[str, Any]]:
    """Verify and return the frozen original training, holdout and calibration partitions."""
    directory = Path(run["run_dir"]) / "publication"
    checkpoint = Path(run["checkpoint"])
    prior = run["holdout_evidence"]
    checks = {
        directory / "contract.json": run["contract_sha256"],
        checkpoint / "model.safetensors": run["weights_sha256"],
        Path(prior["selected_path"]): prior["selected_sha256"],
        Path(prior["prediction_path"]): prior["prediction_sha256"],
    }
    for path, expected in checks.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Changed frozen artifact: {path}")
    raw, evidence = read_selected(Path(prior["selected_path"]))
    if evidence["identity"]["scope"] != "holdout/full" or evidence["identity"][
        "best_model_checkpoint"
    ] != str(checkpoint):
        raise ValueError(
            "Expected the selected checkpoint's full archive-holdout predictions"
        )
    frozen = json.loads((directory / "effective_config.json").read_text())
    cfg = TrainingConfig()
    for key in (
        "dataset_text_column",
        "dataset_label_column",
        "label_separator",
        "max_source_length",
        "max_target_length",
        "max_label_count",
        "label_code_length",
        "max_target_length_buffer",
        "training_input",
        "text_field_separator",
        "input_field_prefixes",
    ):
        setattr(cfg, key, frozen[key])
    holdout = load_manifest(directory, "holdout").reset_index(drop=True)
    validation = load_manifest(directory, "val").reset_index(drop=True)
    train = load_manifest(directory, "original_train")
    source = frozen["hold_out_dataset"]
    cfg.hold_out_dataset = source
    if set(holdout["source_id"]) != {source} or source in set(train["source_id"]) | set(
        validation["source_id"]
    ):
        raise ValueError(
            "The requested held-out archive is not isolated from training/calibration"
        )
    if set(holdout["row_uid"]) & (set(train["row_uid"]) | set(validation["row_uid"])):
        raise ValueError("Holdout row identities overlap training/calibration")
    expected = holdout[["row_uid", "source_id", "record_id"]].copy()
    expected["cod_hash"] = holdout["cod_key"].map(cod_hash)
    expected["labels"] = holdout[cfg.dataset_label_column].map(
        lambda x: end_of_training._split_codes(x, cfg.label_separator)
    )
    expected["predictions"] = expected["labels"]
    original = align_predictions(raw, align_predictions(expected))
    reference = json.loads((directory / "reference.json").read_text())["reference"]
    if (
        reference["fingerprint"] != run["reference_fingerprint"]
        or content_digest({**reference, "fingerprint": ""}) != reference["fingerprint"]
    ):
        raise ValueError("Frozen adaptation exposure inventory changed")
    contract = json.loads((directory / "contract.json").read_text())
    provenance = {
        "checkpoint_sha256": checkpoint_digest(checkpoint),
        "contract_sha256": run["contract_sha256"],
        "holdout_manifest": contract["manifests"]["holdout"],
        "calibration_manifest": contract["manifests"]["val"],
        "original_prediction_sha256": evidence["prediction_sha256"],
        "effective_config_sha256": file_sha256(directory / "effective_config.json"),
        "reference_sha256": file_sha256(directory / "reference.json"),
        "holdout_languages": holdout["language_candidates"].value_counts().to_dict(),
        "historical_training_languages": train["language_candidates"]
        .value_counts()
        .to_dict(),
        "adaptation_languages": sorted(
            {
                language
                for values in reference["adaptation_languages"].values()
                for language in values
            }
        ),
        "backbone_language_exposure": "Not established by the codLLM historical/adaptation inventory",
    }
    return train, holdout, validation, original, cfg, provenance


def verify_inputs(
    run: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, TrainingConfig, dict[str, Any]]:
    """Return the frozen holdout scorer's historical input tuple."""
    _, holdout, validation, original, cfg, provenance = load_pilot_inputs(run)
    return holdout, validation, original, cfg, provenance


def expand_scores(
    unique_records: list[dict[str, Any]], holdout: pd.DataFrame, cfg: TrainingConfig
) -> pd.DataFrame:
    """Restore every held-out record's weight using scores memoized only by exact input text."""
    unique = pd.DataFrame(unique_records).set_index("source")
    if not unique.index.is_unique:
        raise ValueError("Memoized inputs must be unique exact strings")
    columns = ["prediction", "n_tokens", *rc_curve.UNCERTAINTY_SIGNAL_NAMES]
    expanded = unique.loc[holdout[cfg.dataset_text_column], columns].reset_index(
        drop=True
    )
    expanded.insert(0, "row_uid", holdout["row_uid"].to_numpy())
    if len(expanded) != len(holdout) or expanded["row_uid"].duplicated().any():
        raise ValueError("Exact-input score reuse lost original held-out rows")
    return expanded


def analyze_run(run: dict[str, Any], output: Path, config: Config) -> dict[str, Any]:
    """Fit production calibration on validation and score full holdout with production signals."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"Verifying {run['id']}", flush=True)
    holdout, validation, original, cfg, provenance = verify_inputs(run)
    implementation = {
        Path(module.__file__).name: file_sha256(Path(module.__file__))
        for module in (calibration, end_of_training, rc_curve, signals)
    }
    identity = {
        "provenance": provenance,
        "implementation": implementation,
        "runner_sha256": file_sha256(Path(__file__)),
    }
    directory = output / run["archive"]
    directory.mkdir(parents=True, exist_ok=True)
    identity_path = directory / "completed.json"
    unique_path = directory / "unique-inputs" / "predictions.jsonl"
    unique = holdout.drop_duplicates(cfg.dataset_text_column, keep="first")
    if identity_path.exists():
        cached = json.loads(identity_path.read_text())
        if (
            cached["identity"] != identity
            or file_sha256(unique_path) != cached["unique_predictions_sha256"]
        ):
            raise ValueError(
                "Private calibrated cache changed; use a new analysis directory"
            )
        summary = cached["summary"]
        if (
            file_sha256(Path(summary["temperature_path"]))
            != cached["temperature_sha256"]
        ):
            raise ValueError("Cached validation temperature changed")
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            run["checkpoint"], local_files_only=True
        )
        model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                run["checkpoint"], local_files_only=True, dtype="auto"
            )
            .to("cuda")
            .eval()
        )
        print(
            f"{run['id']}: {len(holdout)} held-out rows, {len(unique)} distinct exact inputs; production calibration/scoring",
            flush=True,
        )
        summary = end_of_training.run_end_of_training_uncertainty(
            cfg,
            model,
            tokenizer,
            unique,
            val_df=validation,
            run_dir=directory / "unique-inputs",
            device="cuda",
        )
        if not summary or not summary.get("temperature_applied"):
            raise ValueError(
                "A successfully fitted and applied validation temperature is required"
            )
        del model
        torch.cuda.empty_cache()
        write_json(
            identity_path,
            {
                "identity": identity,
                "summary": summary,
                "unique_predictions_sha256": file_sha256(unique_path),
                "temperature_sha256": file_sha256(Path(summary["temperature_path"])),
            },
        )
    unique_records = [json.loads(line) for line in unique_path.read_text().splitlines()]
    records = expand_scores(unique_records, holdout, cfg)
    write_parquet(directory / "holdout_scores.parquet", records)
    predictions = records["prediction"].map(
        lambda x: end_of_training._split_codes(x, cfg.label_separator)
    )
    labels = holdout[cfg.dataset_label_column].map(
        lambda x: end_of_training._split_codes(x, cfg.label_separator)
    )
    block_pairs = list(
        zip(
            predictions.map(_chapter_block_codes),
            labels.map(_chapter_block_codes),
            strict=True,
        )
    )
    prediction_by_uid = dict(zip(records["row_uid"], predictions, strict=True))
    mismatches = sum(
        prediction_by_uid[row.row_uid] != set(row.predictions)
        for row in original.itertuples()
    )
    curves = {}
    for signal in rc_curve.UNCERTAINTY_SIGNAL_NAMES:
        print(f"{run['id']}: full-row block F1 curve for {signal}", flush=True)
        points = rc_curve.compute_rc_curve_by_coverage(
            records[signal].tolist(),
            block_pairs,
            metric_fn=block_micro_f1,
            direction=rc_curve.UNCERTAINTY_SIGNAL_DIRECTION[signal],
            coverages=config.coverages,
        )
        curves[signal] = [
            {
                "marked_uncertain_percent": 100 * (1 - point.n_kept / len(records)),
                "remaining_block_micro_f1_percent": 100 * point.metric_value,
                "n_remaining": point.n_kept,
            }
            for point in points
        ]
    fit = json.loads(Path(summary["temperature_path"]).read_text())
    return {
        "id": run["id"],
        "archive": run["archive"],
        "arm": "enhanced",
        "rows": len(holdout),
        "unique_exact_inputs": len(unique),
        "provenance": provenance,
        "implementation": implementation,
        "checkpoint": run["checkpoint"],
        "temperature_fit": fit,
        "temperature_applied": True,
        "original_block_micro_f1_percent": 100
        * run["holdout_metrics"]["pub_v1_chapter_block_micro_f1"],
        "regenerated_prediction_mismatches": mismatches,
        "curves": curves,
        "scores_sha256": file_sha256(directory / "holdout_scores.parquet"),
    }


def main() -> None:
    """Write only aggregate curves for export, keeping row-level pipeline outputs on HPC."""
    defaults = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=defaults.evidence)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = Config(evidence=args.evidence)
    if not torch.cuda.is_available():
        raise ValueError("Use an allocated interactive GPU node")
    os.environ["WANDB_MODE"] = "disabled"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ledger = json.loads(config.evidence.read_text())
    runs = [run for run in ledger["runs"] if run["arm"] == "selected"]
    if {run["id"] for run in runs} != {
        "selected/belgium",
        "selected/copenhagen",
    } or not all(run["completion_verified"] for run in runs):
        raise ValueError("Expected both completed enhanced pilot models")
    report = {
        "scope": "holdout/full",
        "metric": "block_micro_f1",
        "arms": ["enhanced"],
        "interactive_job": os.environ.get("LSB_JOBID"),
        "gpu": torch.cuda.get_device_name(),
        "runner_sha256": file_sha256(Path(__file__)),
        "source_ledger_sha256": file_sha256(config.evidence),
        "pipeline": "codllm.uncertainty.end_of_training.run_end_of_training_uncertainty",
        "method": "Validation-fitted temperature applied to token logits; existing signals and coverage ranking; published block micro F1.",
        "ties": "Production stable sort in frozen holdout manifest order; floor(coverage * rows) retained.",
        "memoization": "Identical processed input strings scored once by deterministic per-record greedy inference; all original rows restored before metrics.",
        "config": {**asdict(config), "evidence": str(config.evidence)},
        "runs": [],
    }
    for run in runs:
        report["runs"].append(analyze_run(run, args.output, config))
        write_json(args.output / "holdout_uncertainty.json", report)
        print(f"Completed {run['id']}", flush=True)


if __name__ == "__main__":
    main()
