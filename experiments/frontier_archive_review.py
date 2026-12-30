"""Evaluate validation-fitted review rankings on complete, archive-excluded Frontier populations."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from codllm.config import Config
from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.cli import checkpoint_digest
from codllm.evaluation.scoring import reference_macro_f1
from codllm.metrics import _micro_precision_recall_f1
from codllm.uncertainty import calibration, scored_inference
from codllm.uncertainty.correctness import CorrectnessEstimator, _COLUMNS
from codllm.uncertainty.correctness_features import exact_set_targets, feature_frame
from codllm.uncertainty.end_of_training import _split_codes
from experiments.frontier_b2_holdouts import ARCHIVES, check_partitions
from experiments.frontier_round_methods import BUDGETS, direct
from experiments.publication_correctness import attach_scores
from experiments.publication_council import matrix, review

CPH_SCORES = "3d7b727cb9cab2cee2c2e95fbb55048d2b1005870d29dc9168cff695f4a27911"
AMS_WEIGHTS = "c4038ad0cabedf4ede156a0ba63d3ed65407030fe5443ff7381e78f8fc851727"
AMS_CONFIG = "e2a075e89057701d918c603f6604cdf8fc46986b8c4482f5365d97b47c0198cb"
AMS_SELECTION = "7c40ef21effc91df3e8dd6ee9476d4a22e1fd4703da15b4f04c475fe49bb06da"
LEGACY = "f02f86be094b07be5f634aba9430cb92d850358183c13b423b3d5209379eb6e5"


def inputs(root: Path, city: str) -> tuple:
    """Verify frozen ordinary identity and all original donor and target partitions."""
    source, run, digest = ARCHIVES[city]
    directory = root / "publication-v1/source-comparison/selected" / city / run
    pub = directory / "publication"
    if file_sha256(pub / "contract.json") != digest:
        raise ValueError("Unexpected ordinary contract.")
    step = 263350 if city == "amsterdam" else 463001
    checkpoint = directory / "finetune" / f"checkpoint-{step}"
    selection = pub / "predictions/holdout/full/selected.json"
    if city == "amsterdam" and (
        file_sha256(checkpoint / "model.safetensors") != AMS_WEIGHTS
        or file_sha256(pub / "effective_config.json") != AMS_CONFIG or file_sha256(selection) != AMS_SELECTION
    ):
        raise ValueError("Unexpected Amsterdam model.")
    identity = json.loads(selection.read_text())["identity"]
    if identity["scope"] != "holdout/full" or Path(identity["best_model_checkpoint"]) != checkpoint:
        raise ValueError("Unexpected selected checkpoint.")
    cfg = Config(hf_model=str(checkpoint), device=torch.device("cpu"), per_device_eval_batch_size=32)
    frozen = json.loads((pub / "effective_config.json").read_text())
    for key in (
        "dataset_text_column", "dataset_label_column", "label_separator", "max_source_length", "max_target_length",
        "max_label_count", "label_code_length", "max_target_length_buffer", "training_input", "text_field_separator",
        "input_field_prefixes", "hold_out_dataset",
    ):
        setattr(cfg, key, frozen[key])
    if cfg.training_input != ["cod"] or cfg.hold_out_dataset != source:
        raise ValueError("Wrong archive or model inputs.")
    train, val, hold = (
        load_manifest(pub, name).reset_index(drop=True) for name in ("original_train", "val", "holdout")
    )
    check_partitions(source, train, val, hold)
    print("Verified", city, len(train), len(val), len(hold), flush=True)
    return cfg, checkpoint_digest(checkpoint), train, val, hold


def score_amsterdam(
    root: Path, legacy: Path | None, directory: Path, temperatures_from: Path | None = None,
) -> None:
    """Replay the two Amsterdam-excluded calibrations or reuse their exact archived temperatures."""
    if legacy and file_sha256(legacy) != LEGACY:
        raise ValueError("Expected the archived October temperature implementation.")
    directory.mkdir(mode=0o700, exist_ok=False)
    cfg, digest, train, val, hold = inputs(root, "amsterdam")
    del train
    cfg.device = torch.device("cuda")
    model, tokenizer = scored_inference.load_frozen_coder(cfg)
    settings = dict(
        device="cuda", max_source_length=cfg.max_source_length, max_target_length=cfg.resolved_max_target_length(),
        text_column=cfg.dataset_text_column, label_column=cfg.dataset_label_column,
    )
    if temperatures_from:
        sha = file_sha256(temperatures_from)
        if sha != "c02fd43432f1a940c6c395db7cd3dce6f5dd345f8c0dfbc4abfc115386cccb5f":
            raise ValueError("Expected the frozen Amsterdam final comparison.")
        saved = json.loads(temperatures_from.read_text())
        if saved["checkpoint"] != digest or saved["contract"] != ARCHIVES["amsterdam"][2]:
            raise ValueError("Wrong Amsterdam calibration lineage.")
        prior_temperature = saved["legacy_temperature"]
        fit_metadata = dict(temperature=saved["temperature"], reused_from_sha256=sha)
    else:
        previous = runpy.run_path(str(legacy))["fit_temperature_on_val"](
            model, tokenizer, val, max_records=2000, **settings,
        )
        if previous is None:
            raise ValueError("Legacy calibration failed.")
        prior_temperature = previous.temperature
        fit = calibration.fit_temperature_on_val(model, tokenizer, val, batch_size=32, seed=777, **settings)
        if fit is None:
            raise ValueError("Full calibration failed.")
        fit_metadata = fit.as_dict()
    print("Legacy temperature", prior_temperature, flush=True)
    print("Full temperature", fit_metadata["temperature"], flush=True)
    shards = {}
    for key, frame in (("validation", val), ("holdout", hold)):
        scores = scored_inference.score_frame(
            cfg, model, tokenizer, frame, temperature=fit_metadata["temperature"], legacy_temperature=prior_temperature,
        )
        path = directory / f"{key}.parquet"
        write_parquet(path, scores.assign(row_uid=frame.row_uid))
        shards[key] = file_sha256(path)
        print("Scored", key, len(frame), frame.text.nunique(), flush=True)
    write_json(directory / "scores.json", dict(
        generation=scored_inference.generation_identity(cfg, model, checkpoint_sha256=digest),
        temperature_fit=fit_metadata, legacy_temperature=prior_temperature, shards=shards,
        ordinary_contract=ARCHIVES["amsterdam"][2],
    ))


def breakdown(
    scores: dict[str, np.ndarray], errors: np.ndarray, masks: dict[str, np.ndarray],
) -> dict:
    """Spend one global record budget and count captured errors within each slice."""
    result = {}
    for pct in BUDGETS:
        anchor, _ = review(scores["C1b"], errors, pct)
        for name, confidence in scores.items():
            routed, stats = review(confidence, errors, pct)
            caught = routed & errors
            result.setdefault(name, {})[str(pct)] = dict(
                **stats, **matrix(routed, errors), precision=float(errors[routed].mean()),
                unique_vs_c1b=int((caught & ~anchor).sum()), missed_vs_c1b=int((~routed & anchor & errors).sum()),
                slices={
                    key: dict(reviewed=int((routed & mask).sum()), caught=int((caught & mask).sum()))
                    for key, mask in masks.items()
                },
            )
    return result


def corrected_accuracy_curve(confidence: np.ndarray, errors: np.ndarray) -> list[float]:
    """Return exact accuracy for every integer review percentage after perfect correction."""
    # Keep the same stable high-confidence prefix as publication_council.review, including boundary ties.
    order = np.argsort(-confidence, kind="stable")
    remaining = np.r_[0, np.cumsum(errors[order])]
    accepted = (100 - np.arange(101)) * len(errors) // 100
    return (1 - remaining[accepted] / len(errors)).tolist()


def undisputed_review(
    index: dict, keys: pd.Series, scores: dict[str, np.ndarray], errors: np.ndarray, masks: dict[str, np.ndarray],
) -> dict:
    """Exclude every occurrence after fitting and spend each budget on the reduced population."""
    from experiments.frontier_archive_sensitivity import token

    active = set(index["active"])
    matching = {k for k in keys.unique() if token(index["salt"], k) in active}
    keep = ~keys.isin(matching).to_numpy()
    if keep.sum() < 2:
        raise ValueError("Too few records remaining for review.")
    retained = errors[keep]
    slices = {name: mask[keep] for name, mask in masks.items()}
    rankings = {name: values[keep] for name, values in scores.items()}
    return dict(
        csv_sha256=index["csv_sha256"], active_keys=len(active), excluded_keys=len(matching),
        excluded_rows=int((~keep).sum()), excluded_errors=int(errors[~keep].sum()),
        rows=len(retained), descriptions=int(keys[keep].nunique()), errors=int(retained.sum()),
        accuracy=float((~retained).mean()),
        slices={name: dict(rows=int(mask.sum()), errors=int((mask & retained).sum())) for name, mask in slices.items()},
        methods=breakdown(rankings, retained, slices),
        corrected_accuracy={name: corrected_accuracy_curve(values, retained) for name, values in rankings.items()},
    )


def scored_inputs(root: Path, city: str, directory: Path) -> tuple:
    """Verify score provenance, partition digests and row order before fitting any model."""
    cfg, digest, train, val, hold = inputs(root, city)
    path = directory / "scores.json"
    if city == "copenhagen" and file_sha256(path) != CPH_SCORES:
        raise ValueError("Unexpected Copenhagen score contract.")
    meta = json.loads(path.read_text())
    if meta["generation"]["checkpoint_sha256"] != digest or (
        city == "amsterdam" and meta["ordinary_contract"] != ARCHIVES[city][2]
    ):
        raise ValueError("Ordinary scoring checkpoint mismatch.")
    val, hold = (
        attach_scores(frame, directory / f"{key}.parquet", meta["shards"][key])
        for key, frame in (("validation", val), ("holdout", hold))
    )
    return cfg, digest, train, val, hold, meta


def coding_metrics(
    predictions: dict[str, list[frozenset]], labels: list[frozenset], masks: dict[str, np.ndarray],
) -> dict:
    """Score paired full sets and fixed reference classes on held-out records only."""
    hit = {
        name: np.array([a == b for a, b in zip(values, labels, strict=True)])
        for name, values in predictions.items()
    }
    ordinary = hit["ordinary"]
    return {
        name: dict(
            correct=int(hit[name].sum()), exact_match=float(hit[name].mean()),
            micro_f1=_micro_precision_recall_f1(values, labels)["micro_f1"],
            macro_f1_ref=reference_macro_f1(values, labels),
            gained=int((hit[name] & ~ordinary).sum()), lost=int((ordinary & ~hit[name]).sum()),
            correct_by_slice={k: int((hit[name] & m).sum()) for k, m in masks.items()},
        ) for name, values in predictions.items()
    }


def compare(
    root: Path, city: str, directory: Path, hierarchy: Path | None = None, candidates: Path | None = None,
    interim_step: int | None = None, disagreements: Path | None = None, exclude_disputes: Path | None = None,
) -> dict:
    """Fit C1b on all validation rows and the historical methods on their original donor splits."""
    cfg, digest, train, val, hold, meta = scored_inputs(root, city, directory)
    detector = CorrectnessEstimator.fit(train, val, cfg, dict(checkpoint_sha256=digest), seed=777)
    print("Historical estimators fitted", city, flush=True)
    val = val.sort_values("row_uid").reset_index(drop=True)
    weights = (1 / val.cod_key.map(val.cod_key.value_counts())).to_numpy()
    x = feature_frame(val, cfg, detector.history).to_numpy(float)
    features = feature_frame(hold, cfg, detector.history)
    scores = {
        "C1b": direct(x, exact_set_targets(val, cfg), weights, features.to_numpy(float)),
        "entropy": -hold.scaled_mean_entropy.to_numpy(),
        "legacy_entropy": -hold.legacy_mean_entropy.to_numpy(),
    }
    for name, (learner, sigmoid) in detector.models.items():
        raw = learner.decision_function(features.loc[:, list(_COLUMNS[name])].to_numpy(float))
        scores[name] = sigmoid.predict_proba(raw[:, None])[:, 1]
    identity = None
    predictions = {}
    if hierarchy and candidates:
        from experiments.frontier_archive_hierarchy import hierarchy_scores, selected

        _, identity = selected(root, city, hierarchy, interim_step)
        scores.update(hierarchy_scores(
            cfg, digest, json.loads(candidates.read_text()), identity, val, hold, x, features.to_numpy(float), weights,
            predictions=predictions,
        ))
    print("Rankings frozen", city, flush=True)
    errors = ~exact_set_targets(hold, cfg)
    seen = hold.cod_key.isin(train.cod_key).to_numpy()
    donor = hold.cod_key.isin(val.cod_key).to_numpy()
    single = hold.label.map(lambda s: len(_split_codes(s, cfg.label_separator)) == 1).to_numpy()
    masks = dict(train=seen, validation_only=~seen & donor, unseen=~seen & ~donor, single=single, multi=~single)
    report = breakdown(scores, errors, masks)
    labels = [frozenset(_split_codes(s, cfg.label_separator)) for s in hold.label]
    predictions["ordinary"] = [frozenset(_split_codes(s, cfg.label_separator)) for s in hold.prediction]
    coding = coding_metrics(predictions, labels, masks)
    if coding["ordinary"]["correct"] != int((~errors).sum()):
        raise ValueError("Ordinary exact-set outcomes disagree.")
    replay = {}
    if city == "copenhagen":
        prior = json.loads(Path("docs/publication/reference/holdout_correctness.json").read_text())["archives"][city]
        old = prior["comparison"]
        if prior["score_contract"] != meta["contract_sha256"] or old["errors"] != int(errors.sum()):
            raise ValueError("Prior Copenhagen results used different inputs.")
        for name, method in old["methods"].items():
            replay[name] = [
                report[name][str(p)]["tp"] - round(method["capture_curve"][p]["error_capture"] * old["errors"])
                for p in BUDGETS
            ]
    extra = {}
    if exclude_disputes:
        extra["undisputed"] = undisputed_review(
            json.loads(exclude_disputes.read_text()), hold.cod_key, scores, errors, masks,
        )
    if disagreements:
        from experiments.frontier_archive_sensitivity import sensitivity

        extra["sensitivity"] = sensitivity(
            json.loads(disagreements.read_text()), train, hold, cfg.label_separator, predictions, labels,
        )
    return dict(
        **extra, city=city, checkpoint=digest, contract=ARCHIVES[city][2], train=len(train), validation=len(val),
        rows=len(hold), descriptions=int(hold.cod_key.nunique()), inputs=int(hold.text.nunique()),
        errors=int(errors.sum()), accuracy=float((~errors).mean()),
        scores_sha256=file_sha256(directory / "scores.json"),
        hierarchy=identity, coding=coding,
        temperature=meta["temperature_fit"]["temperature"], legacy_temperature=meta["legacy_temperature"],
        slices={name: dict(rows=int(mask.sum()), errors=int((mask & errors).sum())) for name, mask in masks.items()},
        methods=report, replay_delta=replay,
    )


def main() -> None:
    """Run one private scoring stage or a CPU review comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    calibration_options = parser.add_mutually_exclusive_group()
    calibration_options.add_argument("--legacy", type=Path)
    calibration_options.add_argument("--temperatures-from", type=Path, help="Reuse the frozen Amsterdam temperatures.")
    parser.add_argument("--hierarchy", type=Path)
    parser.add_argument("--interim-step", type=int, help="Explicit snapshot for exploratory holdout scoring only.")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--archive", required=True, choices=ARCHIVES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--disagreements", type=Path, help="Private index for post-scoring sensitivity only.")
    parser.add_argument("--exclude-disputes", type=Path, help="Add reduced queues using the private keys-only index.")
    args = parser.parse_args()
    if args.exclude_disputes and not args.output:
        parser.error("Use --exclude-disputes only with --output.")
    if args.disagreements and not args.output:
        parser.error("Use --disagreements only with --output.")
    if args.interim_step is not None and (not args.hierarchy or args.interim_step <= 0):
        parser.error("Provide a hierarchy and a positive interim step.")
    if bool(args.hierarchy) != bool(args.candidates) or (args.hierarchy and args.legacy):
        parser.error("Provide --hierarchy and --candidates together, separately from --legacy.")
    if args.temperatures_from and (args.archive != "amsterdam" or args.output or args.hierarchy):
        parser.error("Use --temperatures-from only for ordinary Amsterdam scoring.")
    if (args.legacy or args.temperatures_from) and args.archive == "amsterdam" and not args.output:
        score_amsterdam(args.checkpoints, args.legacy, args.scores, args.temperatures_from)
    elif args.hierarchy and not args.output:
        from experiments.frontier_archive_hierarchy import generate_candidates

        cfg, digest, train, val, hold, _ = scored_inputs(args.checkpoints, args.archive, args.scores)
        generate_candidates(
            args.checkpoints, args.archive, args.hierarchy, args.candidates, cfg, digest, train,
            val.sort_values("row_uid").reset_index(drop=True), hold, args.interim_step,
        )
    elif args.output and not args.legacy:
        if args.output.exists():
            raise FileExistsError(args.output)
        write_json(args.output, compare(
            args.checkpoints, args.archive, args.scores, args.hierarchy, args.candidates, args.interim_step,
            args.disagreements, args.exclude_disputes,
        ))
        print("Completed", args.archive, flush=True)
    else:
        parser.error("Use --legacy for Amsterdam scoring or --output for evaluation.")


if __name__ == "__main__":
    main()
