"""Evaluate validation-fitted uncertainty methods on the frontier checkpoint's frozen internal test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from codllm.config import Config
from codllm.evaluation.artifacts import (
    load_manifest,
    training_recipe,
    write_json,
    write_parquet,
)
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.evaluation.splitting import linked_groups
from codllm.uncertainty import calibration, scored_inference
from codllm.uncertainty.comparison import comparison_report
from codllm.uncertainty.correctness import CorrectnessEstimator, exact_set_targets
from codllm.uncertainty.end_of_training import _split_codes
from experiments.publication_correctness import _read, attach_scores
from experiments.publication_review_f1 import review_f1_curves


def main() -> None:
    """Score the frozen validation/test manifests, then fit and evaluate without updating the coder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("score", "report"), required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    runs = _read(Path("docs/publication/reference/paired_bootstrap.json"))["runs"]
    run = next(
        r for r in runs if r["id"] == "cod-p20/floor-0_synthetic-0.3_pretrain-48"
    )
    evidence = run["evidence"]
    checkpoint = Path(evidence["identity"]["best_model_checkpoint"])
    pub = checkpoint.parents[1] / "publication"
    if file_sha256(pub / "contract.json") != run["contract_sha256"] or (
        file_sha256(Path(evidence["selected_path"])) != evidence["selected_sha256"]
    ):
        raise ValueError(
            "The original frontier contract or checkpoint selection changed."
        )
    frozen = _read(pub / "effective_config.json")
    frozen_contract = _read(pub / "contract.json")
    if (
        content_digest(training_recipe(frozen))
        != frozen_contract["training_recipe_digest"]
    ):
        raise ValueError("Frozen frontier configuration and contract disagree.")
    cfg = Config(
        hf_model=str(checkpoint),
        device=torch.device("cuda" if args.stage == "score" else "cpu"),
        per_device_eval_batch_size=32,
    )
    for k in (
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
        "data_seed",
    ):
        setattr(cfg, k, frozen[k])
    if (
        frozen["balance_floor"],
        frozen["multicod_synthetic_ratio"],
        frozen["pretrain_num_train_epochs"],
        frozen["training_input"],
    ) != (0, 0.3, 48, ["cod"]):
        raise ValueError("Unexpected frontier recipe.")
    val, test = (load_manifest(pub, s).reset_index(drop=True) for s in ("val", "test"))
    contract = {
        "run_id": run["id"],
        "contract_sha256": run["contract_sha256"],
        "effective_config_sha256": file_sha256(pub / "effective_config.json"),
        "manifests": frozen_contract["manifests"],
    }
    meta = out / "scoring.json"
    if args.stage == "score":
        if meta.exists():
            raise FileExistsError(meta)
        model, tokenizer = scored_inference.load_frozen_coder(cfg)
        generation = scored_inference.generation_identity(cfg, model)

        def temperature(frame: pd.DataFrame) -> calibration.TemperatureFit:
            """Fit teacher-forced temperature on the specified validation records."""
            fit = calibration.fit_temperature_on_val(
                model,
                tokenizer,
                frame,
                device=str(cfg.device),
                max_source_length=cfg.max_source_length,
                max_target_length=cfg.resolved_max_target_length(),
                text_column=cfg.dataset_text_column,
                label_column=cfg.dataset_label_column,
                batch_size=cfg.per_device_eval_batch_size,
                seed=cfg.resolved_data_seed(),
            )
            if fit is None:
                raise ValueError("Missing validation temperature.")
            return fit

        fit, prefix = temperature(val), temperature(val.iloc[:2000])
        hashes = {}
        for name, frame in (("val", val), ("test", test)):
            scores = scored_inference.score_frame(
                cfg,
                model,
                tokenizer,
                frame,
                temperature=fit.temperature,
                legacy_temperature=prefix.temperature,
            )
            path = out / f"{name}.parquet"
            write_parquet(path, scores.assign(row_uid=frame["row_uid"]))
            hashes[name] = file_sha256(path)
            print(f"Scored {len(frame):,} {name} rows", flush=True)
        write_json(
            meta,
            {
                "contract": contract,
                "generation": generation,
                "shards": hashes,
                "temperature": fit.as_dict(),
                "prefix_temperature": prefix.as_dict(),
            },
        )
        return
    metadata = _read(meta)
    if metadata["contract"] != contract:
        raise ValueError("Frozen partition contract changed.")
    val, test = (
        attach_scores(f, out / f"{s}.parquet", metadata["shards"][s])
        for s, f in (("val", val), ("test", test))
    )
    original_path = Path(evidence["prediction_path"])
    if file_sha256(original_path) != evidence["prediction_sha256"]:
        raise ValueError("Original validation predictions changed.")
    archived = pd.read_parquet(
        original_path, columns=["row_uid", "labels", "predictions"]
    ).set_index("row_uid")
    if not archived.index.is_unique or set(archived.index) != set(val["row_uid"]):
        raise ValueError("Validation prediction identities changed.")
    archived = archived.loc[val["row_uid"]].reset_index()

    def codes(frame: pd.DataFrame, column: str) -> pd.Series:
        """Parse raw emissions and labels with the frozen separator."""
        return frame[column].map(lambda v: _split_codes(v, cfg.label_separator))

    if not codes(val, cfg.dataset_label_column).equals(archived["labels"].map(set)):
        raise ValueError("Original validation labels changed.")
    replay_differences = int(
        (codes(val, "prediction") != archived["predictions"].map(set)).sum()
    )
    train = load_manifest(pub, "original_train")
    for donor in (train, val):
        for k in ("row_uid", "cod_key"):
            if (set(test[k]) & set(donor[k])) - {""}:
                raise ValueError(f"Test overlaps development on {k}.")

        def records(f: pd.DataFrame) -> pd.MultiIndex:
            """Collect nonempty source-record identities."""
            return pd.MultiIndex.from_frame(
                f.loc[f["record_id"].ne(""), ["source_id", "record_id"]]
            )

        if len(records(test).intersection(records(donor))):
            raise ValueError("Test source-record identities cross partitions.")
    seed = cfg.resolved_data_seed()
    identity = dict(
        metadata["generation"],
        validation_scores=metadata["shards"]["val"],
        seed=seed,
        score_contract=content_digest(contract),
    )
    bundle = out / "estimator"
    if not bundle.exists():
        CorrectnessEstimator.fit(train, val, cfg, identity, seed=seed).save(bundle)
    estimator = CorrectnessEstimator.load(bundle, identity)

    def ranks(frame: pd.DataFrame) -> pd.DataFrame:
        """Orient all scores so larger values mean greater confidence."""
        return estimator.predict(frame).assign(
            entropy=-frame["scaled_mean_entropy"],
            legacy_entropy=-frame["legacy_mean_entropy"],
        )

    donor, ranked = ranks(val), ranks(test)
    part = estimator.development_partitions(val)
    correct = exact_set_targets(test, cfg)
    support = estimator.history.label_counts
    labels = test[cfg.dataset_label_column].map(
        lambda v: _split_codes(v, cfg.label_separator)
    )
    report = comparison_report(
        correct,
        dict(ranked.items()),
        groups=linked_groups(test, by_cod=True),
        development_confidence=dict(donor.loc[part == "threshold"].items()),
        calibration_confidence=dict(donor.loc[part == "calibration"].items()),
        calibration_correct=exact_set_targets(val.loc[part == "calibration"], cfg),
        probabilities=dict(ranked.drop(columns=["entropy", "legacy_entropy"]).items()),
        slices={
            "frequency_zero": labels.map(
                lambda codes: any(support.get(c, 0) == 0 for c in codes)
            ),
            "frequency_1_9": labels.map(
                lambda codes: any(1 <= support.get(c, 0) <= 9 for c in codes)
            ),
        },
        references=("entropy", "decoder", "legacy_entropy"),
        seed=seed,
        input_ids=test[cfg.dataset_text_column],
    )
    rows = test.assign(combined=ranked["combined"], exact_match=correct)
    private = out / "test_predictions.parquet"
    write_parquet(
        private,
        rows[
            ["row_uid", "prediction", "combined", "scaled_mean_entropy", "exact_match"]
        ],
    )
    aggregate = dict(
        scope="test",
        **contract,
        checkpoint=checkpoint.name,
        checkpoint_sha256=identity["checkpoint_sha256"],
        predictions_sha256=file_sha256(private),
        temperature=metadata["temperature"],
        prefix_temperature=metadata["prefix_temperature"],
        development=estimator.split_summary,
        validation_replay_differences=replay_differences,
        test_sources=test["source_id"].value_counts().to_dict(),
        comparison=report,
        review_f1=review_f1_curves(
            rows, cfg.dataset_label_column, cfg.label_separator, report
        ),
    )
    write_json(out / "frontier_test.json", aggregate)
    print(f"Evaluated {len(test):,} internal test records", flush=True)


if __name__ == "__main__":
    main()
