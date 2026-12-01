"""Fit and evaluate whole-code-set correctness on the two frozen archive pilots."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from filelock import FileLock

from codllm.config import Config, config_from_env
from codllm.evaluation.artifacts import write_json, write_parquet
from codllm.evaluation.bootstrap import Config as BootstrapConfig
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.evaluation.splitting import linked_groups
from codllm.uncertainty import calibration, scored_inference, signals
from codllm.uncertainty.end_of_training import _split_codes
from experiments.publication_holdout_uncertainty import load_pilot_inputs


def _read(path: Path) -> dict[str, Any]:
    """Read an experiment or publication JSON object."""
    return json.loads(path.read_text())


def attach_scores(
    frame: pd.DataFrame, path: Path, expected_digest: str
) -> pd.DataFrame:
    """Join scores only when the original row identities and their ordering are intact."""
    if file_sha256(path) != expected_digest:
        raise ValueError(f"Changed score shard: {path}")
    scores = pd.read_parquet(path)
    if scores["row_uid"].duplicated().any() or not scores["row_uid"].reset_index(
        drop=True
    ).equals(frame["row_uid"].reset_index(drop=True)):
        raise ValueError("Frozen score row identities or their order changed.")
    return frame.reset_index(drop=True).join(
        scores.drop(columns="row_uid").reset_index(drop=True)
    )


def score_partitions(
    directory: Path,
    cfg: Config,
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    provenance: dict[str, Any],
    legacy: dict[str, Any],
    cap: int | None,
) -> dict[str, Any]:
    """Collect raw, robustly scaled and historically scaled features from the same generations."""
    model, tokenizer = scored_inference.load_frozen_coder(cfg)
    identity = scored_inference.generation_identity(
        cfg, model, checkpoint_sha256=provenance["checkpoint_sha256"]
    )
    fit = calibration.fit_temperature_on_val(
        model,
        tokenizer,
        validation,
        device=str(cfg.device),
        max_source_length=cfg.max_source_length,
        max_target_length=cfg.resolved_max_target_length(),
        text_column=cfg.dataset_text_column,
        label_column=cfg.dataset_label_column,
        max_records=cap,
        batch_size=cfg.per_device_eval_batch_size,
        seed=cfg.resolved_data_seed(),
    )
    if fit is None:
        raise ValueError(
            "Frozen validation has no usable tokens for baseline calibration."
        )
    print(
        f"Fitted temperature {fit.temperature:.4f} on {fit.n_records:,} records",
        flush=True,
    )
    old_temperature = legacy["temperature_fit"]["temperature"]
    hashes = {}
    for name, frame in (("validation", validation), ("holdout", holdout)):
        scores = scored_inference.score_frame(
            cfg,
            model,
            tokenizer,
            frame,
            temperature=fit.temperature,
            legacy_temperature=old_temperature,
        )
        scores.insert(0, "row_uid", frame["row_uid"].to_numpy())
        path = directory / f"{name}.parquet"
        write_parquet(path, scores)
        hashes[name] = file_sha256(path)
        print(
            f"Scored {name}: {len(scores):,} records, {frame[cfg.dataset_text_column].nunique():,} distinct inputs",
            flush=True,
        )
    return {
        "generation": identity,
        "scoring_device": str(cfg.device),
        "temperature_fit": fit.as_dict(),
        "legacy_temperature": old_temperature,
        "shards": hashes,
    }


def compare(
    directory: Path,
    cfg: Config,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    holdout: pd.DataFrame,
    original: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Fit on donor outcomes and compare every selection rule on the same full archive rows."""
    from codllm.uncertainty.comparison import comparison_report
    from codllm.uncertainty.correctness import (
        CorrectnessEstimator,
        estimator_implementation,
        exact_set_targets,
    )

    validation = attach_scores(
        validation, directory / "validation.parquet", metadata["shards"]["validation"]
    )
    scorer_hash = _read(directory / "input.json")["scoring_files"]["signals.py"]
    if metadata["generation"].get("score_implementation", scorer_hash) != scorer_hash:
        raise ValueError("Score features and their frozen generation identity disagree.")
    identity = {
        **metadata["generation"],
        "score_implementation": scorer_hash,
        "score_contract": metadata["contract_sha256"],
        "validation_scores": metadata["shards"]["validation"],
        "seed": seed,
        "detector_implementation": estimator_implementation(),
    }
    path = directory / f"estimator-{seed}"
    if path.exists():
        estimator = CorrectnessEstimator.load(path, expected_identity=identity)
    else:
        estimator = CorrectnessEstimator.fit(
            train, validation, cfg, identity, seed=seed
        )
        estimator.save(path)
        estimator = CorrectnessEstimator.load(path, expected_identity=identity)
    holdout = attach_scores(
        holdout, directory / "holdout.parquet", metadata["shards"]["holdout"]
    )
    partitions = estimator.development_partitions(validation)
    val_prob = estimator.predict(validation)
    prob = estimator.predict(holdout)

    def ranks(frame: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
        """Place all scores in the higher-is-more-confident orientation."""
        return probs.assign(
            entropy=-frame["scaled_mean_entropy"],
            legacy_entropy=-frame["legacy_mean_entropy"],
        )

    donor = ranks(validation, val_prob)
    ranked = ranks(holdout, prob)
    calibration_rows = partitions == "calibration"
    threshold_rows = partitions == "threshold"
    labels = holdout[cfg.dataset_label_column].map(
        lambda value: _split_codes(value, cfg.label_separator)
    )
    counts = estimator.history.label_counts
    seen = holdout["cod_key"].isin(train["cod_key"])
    slices = {
        "frequency_zero": labels.map(
            lambda codes: any(counts.get(c, 0) == 0 for c in codes)
        ),
        "frequency_1_9": labels.map(
            lambda codes: any(1 <= counts.get(c, 0) <= 9 for c in codes)
        ),
        "multi_cod": labels.map(len) > 1,
        "seen_cod": seen,
        "unseen_cod": ~seen,
        "unseen_in_history_and_development": ~seen
        & ~holdout["cod_key"].isin(validation["cod_key"]),
    }
    correct = exact_set_targets(holdout, cfg)
    report = comparison_report(
        correct,
        dict(ranked.items()),
        groups=linked_groups(holdout, by_cod=True),
        development_confidence=dict(donor.loc[threshold_rows].items()),
        probabilities=dict(prob.items()),
        calibration_confidence=dict(donor.loc[calibration_rows].items()),
        calibration_correct=exact_set_targets(validation.loc[calibration_rows], cfg),
        slices=slices,
        references=("entropy", "decoder", "legacy_entropy"),
        replicates=replicates,
        seed=seed,
        input_ids=holdout[cfg.dataset_text_column],
    )
    previous = original.set_index("row_uid")["predictions"].reindex(holdout["row_uid"])
    emitted = holdout["prediction"].map(
        lambda value: _split_codes(value, cfg.label_separator)
    )
    private = (
        holdout[["row_uid", "prediction"]]
        .join(prob)
        .assign(exact_match=correct, scaled_mean_entropy=holdout["scaled_mean_entropy"])
    )
    write_parquet(directory / f"predictions-{seed}.parquet", private)
    return {
        "archive": cfg.hold_out_dataset,
        "score_contract": metadata["contract_sha256"],
        "temperature_fit": metadata["temperature_fit"],
        "legacy_temperature": metadata["legacy_temperature"],
        "development": estimator.split_summary,
        "development_accuracy": estimator.development_accuracy,
        "regenerated_set_differences": sum(
            set(old) != current for old, current in zip(previous, emitted, strict=True)
        ),
        "comparison": report,
        "report_implementation": content_digest(
            [
                inspect.getsource(compare),
                file_sha256(Path(inspect.getfile(comparison_report))),
            ]
        ),
        "estimator_sha256": file_sha256(path),
        "predictions_sha256": file_sha256(directory / f"predictions-{seed}.parquet"),
    }


def run_pilot(
    args: argparse.Namespace, run: dict[str, Any], legacy: dict[str, Any]
) -> dict[str, Any] | None:
    """Bind all private outputs to one immutable input and scoring contract."""
    directory = args.output / run["archive"]
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    train, holdout, val, original, cfg, provenance = load_pilot_inputs(run)
    if legacy["provenance"] != provenance or not legacy["temperature_applied"]:
        raise ValueError("Legacy baseline and frozen checkpoint disagree.")
    cfg.hf_model = run["checkpoint"]
    cfg.device = torch.device(args.device)
    cfg.per_device_eval_batch_size = args.batch_size
    cfg.data_seed = args.seed
    identity = {
        "provenance": provenance,
        "original_train": _read(Path(run["run_dir"]) / "publication/contract.json")[
            "manifests"
        ]["original_train"],
        "batch_size": args.batch_size,
        "calibration_cap": args.calibration_cap,
        "seed": args.seed,
        "legacy_temperature": legacy["temperature_fit"]["temperature"],
        "score_routine": content_digest(inspect.getsource(score_partitions)),
        "scoring_files": {
            Path(m.__file__).name: file_sha256(Path(m.__file__))
            for m in (calibration, signals, scored_inference)
        },
    }
    digest = content_digest(identity)
    with FileLock(str(directory / ".lock"), timeout=0):
        contract = directory / "input.json"
        if contract.exists():
            frozen = _read(contract)
            if args.stage == "compare":
                # This stage reads checksum-verified emissions; its running process never scores tokens.
                for key in ("scoring_files", "score_routine"):
                    identity[key] = frozen[key]
                digest = content_digest(identity)
            if frozen != identity:
                raise ValueError(
                    "Experiment inputs or scoring implementation changed. Use a fresh output directory."
                )
        elif args.stage == "compare" or any(
            p.name != ".lock" for p in directory.iterdir()
        ):
            raise ValueError("An existing matching scoring contract is required.")
        else:
            write_json(contract, identity)
        path = directory / "scores.json"
        if path.exists():
            metadata = _read(path)
            if args.stage != "compare" and metadata["scoring_device"] != str(
                cfg.device
            ):
                raise ValueError(
                    "This scoring cache used a different device. Choose a new output directory."
                )
            if metadata["contract_sha256"] != digest or any(
                file_sha256(directory / f"{name}.parquet") != metadata["shards"][name]
                for name in ("validation", "holdout")
            ):
                raise ValueError("Frozen score artifacts changed.")
        elif args.stage == "compare":
            raise ValueError("Run the scoring stage first.")
        else:
            metadata = score_partitions(
                directory, cfg, val, holdout, provenance, legacy, args.calibration_cap
            )
            metadata["contract_sha256"] = digest
            write_json(path, metadata)
        if args.stage in {"compare", "all"}:
            report = compare(
                directory,
                cfg,
                train,
                val,
                holdout,
                original,
                metadata,
                seed=args.seed,
                replicates=args.replicates,
            )
            destination = directory / f"comparison-{args.seed}-{args.replicates}.json"
            write_json(destination, report)
            print(f"Wrote {destination}", flush=True)
            return report
    return None


def main() -> None:
    """Run scoring on an accelerator or fit and report on CPU from verified score shards."""
    cfg = config_from_env()
    bootstrap = BootstrapConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", choices=["belgium", "copenhagen"])
    parser.add_argument("--stage", choices=["score", "compare", "all"], default="all")
    parser.add_argument(
        "--batch-size", type=int, default=cfg.per_device_eval_batch_size
    )
    parser.add_argument("--device", default=str(cfg.device))
    parser.add_argument(
        "--calibration-cap", type=int, default=cfg.uncertainty_temperature_max_records
    )
    parser.add_argument("--replicates", type=int, default=bootstrap.replicates)
    parser.add_argument("--seed", type=int, default=bootstrap.seed)
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or (args.calibration_cap is not None and args.calibration_cap < 1)
        or args.replicates < 0
    ):
        parser.error(
            "Batch size and optional cap must be positive, and replicates must be nonnegative."
        )
    ledgers = Path("docs/publication/reference")
    runs = _read(ledgers / "source_transfer_pilot_results.json")["runs"]
    legacy = {r["id"]: r for r in _read(ledgers / "holdout_uncertainty.json")["runs"]}
    selected = [
        r
        for r in runs
        if r["arm"] == "selected"
        and (args.archive is None or r["archive"] == args.archive)
    ]
    expected = {args.archive} if args.archive else {"belgium", "copenhagen"}
    if {r["archive"] for r in selected} != expected or not all(
        r["completion_verified"] for r in selected
    ):
        raise ValueError("Expected the completed enhanced archive pilots.")
    reports = {}
    for run in selected:
        report = run_pilot(args, run, legacy[run["id"]])
        if report is not None:
            reports[run["archive"]] = report
    if reports and args.archive is None:
        write_json(
            args.output / "holdout_correctness.json",
            {"scope": "holdout/full", "archives": reports},
        )


if __name__ == "__main__":
    main()
