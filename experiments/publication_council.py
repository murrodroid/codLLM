"""Exploratory shared-test referral comparison for the three selected Frontier council members."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.evaluation.splitting import linked_groups
from codllm.inference.council_manifest import CouncilManifest, MemberSpec, create_council, load_council
from codllm.inference.council_run import predict_bundle, replay_council
from codllm.uncertainty.correctness import CorrectnessEstimator, _validate_donors
from codllm.uncertainty.correctness_features import exact_set_targets
from codllm.uncertainty.scored_inference import generation_identity, load_frozen_coder, score_frame

MEMBERS = (
    ("30759425_1", 678973, "769511154ae25a982aebcff62ea712e7ed424e3bbc052709992087888ebd7bce"),
    ("30775422_2", 934900, "4bd864ec63f3c32c0cf2e36d22ba44621133c08bbd44400e19c554e2eeff607d"),
    ("30775422_3", 497276, "e8fe4d84f877d04084e46c813480a6326b1f97a5765c910ff90bb12ee0bc8602"),
)


def members(root: Path) -> list[MemberSpec]:
    """Require the original selected steps and identical shared partitions."""
    specs = []
    shared = []
    for i, (run, step, digest) in enumerate(MEMBERS, start=1):
        name = f"frontier-council-{i}"
        directory = root / name / f"run-{run}"
        contract = directory / "publication/contract.json"
        if file_sha256(contract) != digest:
            raise ValueError(f"Changed publication contract for {name}.")
        partitions = json.loads(contract.read_text())["manifests"]
        shared.append([partitions[key] for key in ("test", "calibration")])
        selected = json.loads((contract.parent / "predictions/val/selected.json").read_text())
        checkpoint = directory / f"finetune/checkpoint-{step}"
        if Path(selected["identity"]["best_model_checkpoint"]).resolve() != checkpoint.resolve():
            raise ValueError(f"Changed selected checkpoint for {name}.")
        specs.append(MemberSpec(name, checkpoint, contract))
    if any(entry != shared[0] for entry in shared):
        raise ValueError("Council shared partitions disagree.")
    return specs


def score(root: Path, output: Path, registry: Path) -> None:
    """Freeze the harness, export primary validation signals and score independent shared pools."""
    specs = members(root)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    council = create_council(output / "council.json", specs, specs[0].id, registry=registry)
    primary = council.members[0]
    cfg = primary.config()
    pub = primary.training_contract.parent
    print("Frozen council", council.council_id, cfg.device, flush=True)
    validation = load_manifest(pub, "val").reset_index(drop=True)
    model, tokenizer = load_frozen_coder(cfg)
    if generation_identity(cfg, model) != primary.generation:
        raise ValueError("Primary policy drift.")
    signals = score_frame(cfg, model, tokenizer, validation[["text"]])
    del model
    path = output / "validation.parquet"
    write_parquet(path, signals.assign(row_uid=validation.row_uid))
    write_json(output / "validation.json", {"sha256": file_sha256(path), "generation": primary.generation})
    print("Primary validation complete.", flush=True)
    for name in ("calibration", "test"):
        inputs = load_manifest(pub, name)[["row_uid", "text"]]
        predict_bundle(council, inputs, output / name, id_column="row_uid")
        print(name, "scored", len(inputs), "records", inputs.text.nunique(), "inputs", flush=True)


def donor_mask(frame: pd.DataFrame) -> np.ndarray:
    """Assign alternating connected components after seeded hashing of their minimum UID."""
    groups = linked_groups(frame, by_cod=True)
    names = frame.row_uid.groupby(groups).min()
    order = sorted(names.index, key=lambda g: hashlib.sha256(f"777:{names.loc[g]}".encode()).digest())
    if len(order) < 2:
        raise ValueError("Insufficient independent calibration groups.")
    return np.isin(groups, order[::2])


def stack_features(frame: pd.DataFrame) -> np.ndarray:
    """Order features as primary logit, exact support, block support and invalid fraction."""
    p = frame.primary_p.clip(1e-6, 1 - 1e-6)
    return np.column_stack((np.log(p / (1 - p)), frame.vote_support, frame.block_support, frame.invalid_fraction))


def stack(donors: pd.DataFrame, outcomes: np.ndarray, target: pd.DataFrame) -> dict:
    """Fit the matched and augmented stacks on identical non-test donors with separate calibration."""
    fit = donor_mask(donors)
    if any(len(np.unique(outcomes[mask])) < 2 for mask in (fit, ~fit)):
        raise ValueError("Both shared donor halves need correct and incorrect records.")
    x = stack_features(donors)
    z = stack_features(target)
    result = {}
    for key, width in (("primary_only_p", 1), ("augmented_p", 4)):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=1000))
        model.fit(x[fit, :width], outcomes[fit])
        sigmoid = LogisticRegression(max_iter=1000)
        sigmoid.fit(model.decision_function(x[~fit, :width])[:, None], outcomes[~fit])
        donor_scores = sigmoid.predict_proba(model.decision_function(x[~fit, :width])[:, None])[:, 1]
        result[key] = (
            sigmoid.predict_proba(model.decision_function(z[:, :width])[:, None])[:, 1],
            best_threshold(donor_scores, ~outcomes[~fit]),
        )
    return result


def review(confidence: np.ndarray, errors: np.ndarray, pct: int) -> tuple[np.ndarray, dict]:
    """Accept highest confidence first, favor earlier manifest rows and average boundary ties separately."""
    if not np.isfinite(confidence).all() or len(confidence) != len(errors):
        raise ValueError("Missing or invalid confidence.")
    keep = max(1, (100 - pct) * len(errors) // 100)
    order = np.argsort(-confidence, kind="stable")
    routed = np.zeros(len(errors), dtype=bool)
    routed[order[keep:]] = True
    threshold = confidence[order[keep - 1]]
    tied = confidence == threshold
    expected = errors[confidence < threshold].sum() + errors[tied].mean() * routed[tied].sum()
    caught = int((routed & errors).sum())
    return routed, dict(
        reviewed=int(routed.sum()), caught=caught, capture=caught / int(errors.sum()) if errors.any() else None,
        accepted_risk=(int(errors.sum()) - caught) / keep, random_tie_caught=float(expected),
    )


def compare(frame: pd.DataFrame, errors: np.ndarray, pct: int) -> dict:
    """Evaluate every queue on the same primary errors and compare discordant referrals."""
    methods = ["primary_p", "primary_only_p", "augmented_p", "vote_support", "entropy", "shared_entropy"]
    result = {}
    baseline, _ = review(frame.primary_p.to_numpy(), errors, pct)
    for key in methods:
        confidence = frame[key].to_numpy() * (-1 if "entropy" in key else 1)
        routed, info = review(confidence, errors, pct)
        info.update(
            caught_only_here=int((routed & ~baseline & errors).sum()),
            caught_only_baseline=int((~routed & baseline & errors).sum()),
        )
        result[key] = info | matrix(routed, errors)
    return result


def matrix(routed: np.ndarray, errors: np.ndarray) -> dict:
    """Count review flags as positives and primary reference mismatches as actual positives."""
    return dict(
        tp=int((routed & errors).sum()), tn=int((~routed & ~errors).sum()),
        fp=int((routed & ~errors).sum()), fn=int((~routed & errors).sum()),
        accuracy=float((routed == errors).mean()), accepted_accuracy=float((~errors[~routed]).mean())
        if (~routed).any() else None,
    )


def best_threshold(confidence: np.ndarray, errors: np.ndarray) -> float:
    """Maximize binary accuracy over intact calibration ties. Prefer fewer referrals on equal accuracy."""
    levels, inverse = np.unique(confidence, return_inverse=True)
    gain = np.bincount(inverse, weights=np.where(errors, 1, -1))
    count = int(np.argmax(np.r_[0, gain.cumsum()]))
    return float(0 if count == 0 else np.nextafter(levels[count - 1], np.inf))


def table(
    council: CouncilManifest, directory: Path, frame: pd.DataFrame, detector: CorrectnessEstimator,
) -> pd.DataFrame:
    """Reconstruct the original row order and derive confidence without access to the targets."""
    decisions, evidence = replay_council(council, directory)
    if evidence.attrs["input_sha256"] != content_digest([frame.row_uid.tolist(), frame.text.tolist()]):
        raise ValueError("Bundle has different model inputs.")
    if not decisions.row_id.equals(frame.row_uid):
        raise ValueError("Council row order differs from frozen manifest.")
    primary = evidence.loc[evidence.member_id == council.primary].reset_index(drop=True)
    if not primary.row_id.equals(frame.row_uid):
        raise ValueError("Primary evidence changed order.")
    probabilities = detector.predict(primary.assign(text=frame.text))
    result = pd.DataFrame(dict(
        row_uid=frame.row_uid, primary=primary.raw_tokens.map(list), prediction=primary.prediction,
        primary_p=probabilities.combined, entropy=primary.mean_entropy, vote_support=decisions.primary_exact_support,
        block_support=decisions.primary_block_support,
        invalid_fraction=decisions.invalid_members / decisions.member_count,
        shared_entropy=evidence.groupby("row_id", sort=False).mean_entropy.mean().reindex(frame.row_uid).to_numpy(),
        no_majority=decisions.needs_review,
    ))
    result["majority"] = [s if s is not None else p for s, p in zip(decisions.majority, result.primary, strict=True)]
    for member in council.members:
        result[member.id] = evidence.loc[evidence.member_id == member.id].set_index("row_id").raw_tokens.reindex(
            frame.row_uid
        ).tolist()
    return result


def report(root: Path, output: Path) -> None:
    """Check all donor boundaries, fit on development only, then evaluate fixed queues on the common test."""
    if (output / "summary.json").exists() or (output.parent / "results.parquet").exists():
        raise FileExistsError("Use a fresh private destination.")
    council = load_council(output / "council.json")
    specs = members(root)
    if [m.checkpoint for m in specs] != [m.checkpoint for m in council.members] or council.primary != specs[0].id:
        raise ValueError("Wrong council.")
    primary = council.members[0]
    cfg = primary.config()
    pub = primary.training_contract.parent
    calibration = load_manifest(pub, "calibration").reset_index(drop=True)
    test = load_manifest(pub, "test").reset_index(drop=True)
    _validate_donors(calibration, test, cfg)
    shared = pd.concat([calibration, test], ignore_index=True)
    for spec in reversed(specs):
        validation = load_manifest(spec.training_contract.parent, "val").reset_index(drop=True)
        train = load_manifest(spec.training_contract.parent, "original_train")
        _validate_donors(train, shared, cfg)
        _validate_donors(validation, shared, cfg)
        print("Verified disjoint shared pools for", spec.id, flush=True)
        if spec.id != council.primary:
            del train
    path = output / "validation.parquet"
    expected = dict(sha256=file_sha256(path), generation=primary.generation)
    if json.loads((output / "validation.json").read_text()) != expected:
        raise ValueError("Changed validation evidence.")
    signals = pd.read_parquet(path)
    if not signals.row_uid.equals(validation.row_uid):
        raise ValueError("Primary validation alignment failed.")
    validation = validation.join(signals.drop(columns="row_uid"))
    detector = CorrectnessEstimator.fit(train, validation, cfg, primary.generation)
    del train
    print("Primary detector fitted.", flush=True)
    donors = table(council, output / "calibration", calibration, detector)
    y = exact_set_targets(donors.assign(label=calibration.label), cfg)
    donors = donors.join(calibration[["cod_key", "source_id", "record_id"]])
    fit = donor_mask(donors)
    halves = {}
    for key, mask in (("fit", fit), ("sigmoid", ~fit)):
        subset = donors.loc[mask]
        halves[key] = dict(
            records=len(subset), groups=len(np.unique(linked_groups(subset, by_cod=True))),
            errors=int((~y[mask]).sum()), sources=int(subset.source_id.nunique()),
        )
    print("Calibration split", halves, flush=True)
    results = table(council, output / "test", test, detector)
    thresholds = {"primary_p": best_threshold(donors.primary_p.to_numpy()[~fit], ~y[~fit])}
    for key, (scores, threshold) in stack(donors, y, results).items():
        results[key] = scores
        thresholds[key] = threshold
    write_parquet(output.parent / "results.parquet", results)
    errors = ~exact_set_targets(results.assign(label=test.label), cfg)
    truth = test.label.map(lambda v: frozenset(x.strip() for x in v.split(cfg.label_separator)))
    exact = {key: int((results[key].map(frozenset) == truth).sum()) for key in ["majority", *(s.id for s in specs)]}
    if exact[council.primary] != int((~errors).sum()):
        raise ValueError("Primary reference comparison mismatch.")
    checks = {}
    for key, threshold in thresholds.items():
        p = results[key].to_numpy()
        checks[key] = dict(
            threshold=threshold, brier=float(np.mean((p - (~errors).astype(float)) ** 2)),
            default=matrix(p < 0.5, errors), calibration_best=matrix(p < threshold, errors),
        )
    summary = dict(
        council=council.council_id, checkpoints=[m.checkpoint_sha256 for m in council.members], halves=halves,
        primary_partitions={
            k: {n: v[n] for n in ("rows", "groups", "errors")} for k, v in detector.split_summary.items()
        },
        test=dict(records=len(errors), descriptions=int(test.cod_key.nunique()), errors=int(errors.sum()),
                  no_majority=int(results.no_majority.sum()), exact=exact),
        calibration=checks,
        review={str(pct): compare(results, errors, pct) for pct in (5, 10, 20, 30, 40, 50)},
    )
    write_json(output / "summary.json", summary)
    print("Report completed.", flush=True)


def main() -> None:
    """Run the separately allocated inference and fitting stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("score", "report"), required=True)
    args = parser.parse_args()
    if args.stage == "score":
        score(args.root, args.output, Path("data/raw/ICD10h_Masterlist_2024.xlsx"))
    else:
        report(args.root, args.output)


if __name__ == "__main__":
    main()
