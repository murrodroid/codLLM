"""Refit Frontier review models on frozen validation donors and evaluate the full internal test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from codllm.config import Config
from codllm.evaluation.artifacts import load_manifest, write_json
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.evaluation.splitting import linked_groups
from codllm.uncertainty.correctness import CorrectnessEstimator, _COLUMNS
from codllm.uncertainty.correctness_features import exact_set_targets, feature_frame
from codllm.uncertainty.end_of_training import _split_codes
from experiments.frontier_rerank import CodeSet, crossfit, fold_ids
from experiments.frontier_round_methods import (
    BUDGETS, blends, direct, evaluate, hierarchy_features, in_pool, paired_rank, sensitivity,
)
from experiments.publication_correctness import attach_scores
from experiments.publication_council import review
from experiments.publication_frontier_rerank import EQUAL_WEIGHTS
from experiments.publication_frontier_search import EQUAL, ORDINARY

REFERENCE = Path("docs/publication/reference")
SCORING = "7c8b4959cdff83afa9be514e9b40ca59dbdfe912356543a422851f45085c88f5"
ESTIMATOR = "72f8c4804daa4f813a6211dbb314a66092a54648ffcc87281c9c62562e9c2b57"


def ordinary(root: Path, older: Path) -> tuple:
    """Verify both score shards, the ordinary contract and the previous detector before reuse."""
    pub = root / ORDINARY / "publication"
    if file_sha256(older / "scoring.json") != SCORING or file_sha256(older / "estimator") != ESTIMATOR:
        raise ValueError("Unexpected earlier scoring artifacts.")
    meta = json.loads((older / "scoring.json").read_text())
    contract = meta["contract"]
    for key in ("contract", "effective_config"):
        if file_sha256(pub / f"{key}.json") != contract[key + "_sha256"]:
            raise ValueError("Changed ordinary configuration.")
    cfg = Config(device=torch.device("cpu"))
    frozen = json.loads((pub / "effective_config.json").read_text())
    for key in (
        "dataset_text_column", "dataset_label_column", "training_input", "label_separator", "data_seed",
        "text_field_separator", "input_field_prefixes",
    ):
        setattr(cfg, key, frozen[key])
    val, test = (
        attach_scores(load_manifest(pub, name), older / f"{name}.parquet", meta["shards"][name])
        for name in ("val", "test")
    )
    seed = cfg.resolved_data_seed()
    identity = dict(
        meta["generation"], validation_scores=meta["shards"]["val"], seed=seed, score_contract=content_digest(contract),
    )
    try:
        estimator = CorrectnessEstimator.load(older / "estimator", identity)
        source = "bundle"
    except ValueError as exc:
        if "implementation differs" not in str(exc):
            raise
        # The frozen bundle pins implementation bytes. Refit without deserializing a mismatched model.
        estimator = CorrectnessEstimator.fit(load_manifest(pub, "original_train"), val, cfg, identity, seed=seed)
        source = "refit"
    print("Ordinary scores and detector verified", source, flush=True)
    val = val.sort_values("row_uid").reset_index(drop=True)
    test = test.set_index("row_uid").loc[load_manifest(root / EQUAL / "publication", "test").row_uid].reset_index()
    xv = feature_frame(val, cfg, estimator.history).to_numpy(float)
    features = feature_frame(test, cfg, estimator.history)
    scores = {"entropy": -test.scaled_mean_entropy.to_numpy(), "legacy_entropy": -test.legacy_mean_entropy.to_numpy()}
    for name, (model, sigmoid) in estimator.models.items():
        raw = model.decision_function(features.loc[:, list(_COLUMNS[name])].to_numpy(float))
        scores[name] = sigmoid.predict_proba(raw[:, None])[:, 1]
    return cfg, val, test, xv, features.to_numpy(float), scores, source, identity["checkpoint_sha256"]


def sets(column: pd.Series, cfg: Config) -> list[CodeSet]:
    """Parse emitted and reference sets identically."""
    return [frozenset(_split_codes(s, cfg.label_separator)) for s in column]


def aligned(data: dict, frame: pd.DataFrame, key: str, cfg: Config) -> tuple:
    """Verify input order and use the exact emission from the ordinary signal pass."""
    requests, indices = data["requests"], np.asarray(data[key])
    if not np.array_equal(np.unique(indices), np.arange(len(requests))):
        raise ValueError("Missing or unused inputs.")
    if [requests[i]["text"] for i in indices] != frame.text.tolist():
        raise ValueError("Input alignment failed.")
    emitted = sets(frame.prediction, cfg)
    differs = sum(frozenset(requests[i]["ordinary"]) != s for i, s in zip(indices, emitted, strict=True))
    cache = {(i, s): None for i, s in zip(indices, emitted, strict=True)}
    features = {k: hierarchy_features(requests[k[0]], k[1]) for k in cache}
    extra = np.asarray([features[i, s] for i, s in zip(indices, emitted, strict=True)])
    return requests, indices, extra, differs


def fit_direct(
    x: np.ndarray, xt: np.ndarray, y: np.ndarray, weight: np.ndarray, folds: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Record five held-group results and refit on all donors with unchanged settings."""
    oof = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        mask = folds == fold
        oof[mask] = direct(x[~mask], y[~mask], weight[~mask], x[mask])
    counts = {str(p): review(oof, ~y, p)[1]["caught"] for p in BUDGETS}
    return direct(x, y, weight, xt), counts


def verify_replay(report: dict, b2: dict) -> dict:
    """Expose any discrepancies versus previously archived queues at the three fixed budgets."""
    old = json.loads((REFERENCE / "frontier_test.json").read_text())["comparison"]["methods"]
    archived = json.loads((REFERENCE / "frontier_b2_test.json").read_text())
    differences = {}
    for method, data in old.items():
        differences[method] = [
            report[method]["row"][str(p)]["tp"] - round(data["capture_curve"][p]["error_capture"] * 11172)
            for p in BUDGETS
        ]
    for name, current in (("b2", b2), ("b2_on_ordinary_errors", report)):
        differences[name] = [current["B2"]["row"][str(p)]["tp"] - archived[name][str(p)]["tp"] for p in BUDGETS]
    return differences


def filtered_test(
    index: dict, keys: pd.Series, scores: dict[str, np.ndarray], errors: np.ndarray, single: np.ndarray, saved: dict,
) -> dict:
    """Verify all unfiltered record queues before applying the holdout exclusion and review rules."""
    from experiments.frontier_archive_review import breakdown, undisputed_review

    controls = breakdown(scores, errors, {})
    for name, budgets in controls.items():
        for pct, current in budgets.items():
            previous = saved["ordinary"][name]["row"][pct]
            if any(current[key] != previous[key] for key in ("tp", "fp", "tn", "fn")):
                raise ValueError(f"Unfiltered replay changed for {name} at {pct}%.")
    return dict(
        rows=len(keys), errors=int(errors.sum()), methods=controls,
        undisputed=undisputed_review(index, keys, scores, errors, dict(single=single, multi=~single)),
    )


def run(root: Path, older: Path, validation: Path, test_dir: Path, exclude_disputes: Path | None = None) -> dict:
    """Fit on validation only. Reveal test outcomes after all score vectors are frozen."""
    cfg, val, test, x, xt, scores, source, digest = ordinary(root, older)
    dev, external = (json.loads((d / "scored.json").read_text()) for d in (validation, test_dir))
    if not external["full"] or (len(val), len(test)) != (75536, 76929):
        raise ValueError("Expected the full frozen partitions.")
    for data in (dev, external):
        evidence = data["evidence"]
        if (evidence["hierarchy_weights"], evidence["ordinary_weights"], evidence["codec"]) != (
            EQUAL_WEIGHTS, digest, dev["evidence"]["codec"],
        ):
            raise ValueError("Candidate and ordinary scoring identities differ.")
    vr, vi, hv, changed = aligned(dev, val, "indices", cfg)
    tr, ti, ht, changed_test = aligned(external, test, "positions", cfg)
    if changed != 35 or changed_test:
        raise ValueError("Unexpected ordinary replay differences.")
    y = exact_set_targets(val, cfg)
    labels = sets(val.label, cfg)
    weights = (1 / val.cod_key.map(val.cod_key.value_counts())).to_numpy()
    folds = fold_ids(linked_groups(val, by_cod=True))
    extra, target = np.c_[x, hv], np.c_[xt, ht]
    if exclude_disputes:
        scores["C1b"] = direct(x, y, weights, xt)
        scores["C1d"] = direct(extra, y, weights, target)
        _, confidence = crossfit(vr, vi, labels, weights, folds, expand=False, external=tr)
        scores["B2"] = confidence[ti]
        saved = json.loads((REFERENCE / "frontier_round.json").read_text())
        report = filtered_test(
            json.loads(exclude_disputes.read_text()), test.cod_key, scores, ~exact_set_targets(test, cfg),
            np.array([len(s) == 1 for s in sets(test.label, cfg)]), saved,
        )
        report["evidence"] = dict(older=source, scoring=SCORING, ordinary=digest, hierarchy=EQUAL_WEIGHTS)
        report["generation"] = {k: external["evidence"][k] for k in saved["generation"]}
        return report
    oof = {}
    for name in ("C1a", "C1b", "C1c", "C1d"):
        train, predict = (x, xt) if name in ("C1a", "C1b") else (extra, target)
        w = weights if name in ("C1b", "C1d") else np.ones_like(weights)
        scores[name], oof[name] = fit_direct(train, predict, y, w, folds)
        print(name, "fitted", flush=True)
    present = in_pool(vr, vi, labels)
    scores["C4_presence"] = direct(extra, present, weights, target)
    predictions = {}
    for name, w in (("B2", weights), ("C4", weights * present)):
        pred, confidence = crossfit(
            vr, vi, labels, w, folds, expand=False, external=tr, normalize_pool=name == "C4",
        )
        predictions[name] = [pred[i] for i in ti]
        scores[name] = confidence[ti]
    scores["C4"] *= scores["C4_presence"]
    print("B2 and conditional C4 fitted", flush=True)
    scores["pair_control"] = paired_rank(x, ~y, xt, focused=False)
    scores["C6"] = paired_rank(x, ~y, xt)
    scores.update(blends(scores))
    print("Scores frozen", len(scores), flush=True)
    truth = sets(test.label, cfg)
    errors = ~exact_set_targets(test, cfg)
    if errors.sum() != 11172:
        raise ValueError("Ordinary target mismatch.")
    groups = pd.factorize(test.cod_key)[0]
    single = np.array([len(s) == 1 for s in truth])
    main = evaluate(scores, errors, groups, single)
    missing = ~in_pool(tr, ti, truth)
    missing_queues = {
        method: {str(p): review(scores[method], missing, p)[1]["caught"] for p in BUDGETS}
        for method in ("B2", "C4_presence", "C4")
    }
    own = {}
    for name, pred in predictions.items():
        wrong = np.array([s != label for s, label in zip(pred, truth, strict=True)])
        rankings = scores if name == "B2" else {"B2": scores["B2"], name: scores[name]}
        own[name] = dict(
            errors=int(wrong.sum()), wrong_order=int((wrong & ~missing).sum()),
            queues=evaluate(rankings, wrong, groups, single),
        )
    return dict(
        ordinary=main, own=own, rows=len(test), descriptions=int(groups.max() + 1), budgets=list(BUDGETS),
        errors=int(errors.sum()), single_errors=int((errors & single).sum()),
        single_once_errors=int((errors & single & (np.bincount(groups)[groups] == 1)).sum()),
        validation=dict(rows=len(val), changed=changed, errors=int((~y).sum()), missing=int((~present).sum()), oof=oof),
        missing=int(missing.sum()), missing_caught=missing_queues,
        replay_delta=verify_replay(main, own["B2"]["queues"]),
        sensitivity=sensitivity(scores, errors, groups),
        evidence=dict(older=source, scoring=SCORING, ordinary=digest, hierarchy=EQUAL_WEIGHTS),
        generation={
            k: external["evidence"][k] for k in ("device", "batch_size", "precision", "width", "unique_inputs")
        },
    )


def main() -> None:
    """Write only aggregate metrics to a fresh destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoints", "older", "validation", "test", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exclude-disputes", type=Path, help="Compare the nine archive queues on remaining test rows.")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, exist_ok=False)
    report = run(args.checkpoints, args.older, args.validation, args.test, args.exclude_disputes)
    write_json(args.output / "summary.json", report)
    if args.exclude_disputes:
        print("Unfiltered control counts verified. Retained rows", report["undisputed"]["rows"], flush=True)
    else:
        print("Completed. Replay differences", report["replay_delta"], flush=True)


if __name__ == "__main__":
    main()
