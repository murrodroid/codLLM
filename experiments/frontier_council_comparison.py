"""Exploratory paired B2 and council review on the intersection of two frozen internal tests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.splitting import linked_groups
from codllm.uncertainty.correctness_features import HistoryIndex, model_phrases
from codllm.uncertainty.end_of_training import _split_codes
from experiments.frontier_rerank import crossfit, fold_ids, proposals
from experiments.publication_frontier_rerank import EQUAL_WEIGHTS, rescore
from experiments.publication_frontier_search import EQUAL, ORDINARY, frozen_inputs, generate

COUNCIL = "frontier-council/frontier-council-1/run-30759425_1/publication"
ORDINARY_TEST = "8b7a1ed23f2223e72359a658b47eda238b13e7ed4695ed13b32eb124576d6bff"


def shared(root: Path, full: bool = False) -> pd.DataFrame:
    """Preserve council manifest order and reject differences in record, input or reference."""
    if file_sha256(root / COUNCIL / "contract.json") != (
        "769511154ae25a982aebcff62ea712e7ed424e3bbc052709992087888ebd7bce"
    ):
        raise ValueError("Unexpected council primary.")
    council = load_manifest(root / COUNCIL, "test").reset_index(drop=True)
    test = load_manifest(root / EQUAL / "publication", "test")
    ordinary = load_manifest(root / ORDINARY / "publication", "test")
    common = test.reset_index(drop=True) if full else council[council.row_uid.isin(test.row_uid)].reset_index(drop=True)
    keys = ["source_id", "record_id", "cod_key", "text", "language"]
    if not len(common) or not council.row_uid.is_unique:
        raise ValueError("Missing or repeated paired rows.")
    for frame in (ordinary, test):
        if not frame.row_uid.is_unique:
            raise ValueError("Repeated test identity.")
        aligned = frame.set_index("row_uid").loc[common.row_uid]
        if not common[keys].equals(aligned[keys].reset_index(drop=True)) or any(
            _split_codes(a, ",") != _split_codes(b, ",") for a, b in zip(common.label, aligned.label, strict=True)
        ):
            raise ValueError("Incompatible shared test rows.")
    return common


def prepare(root: Path, ordinary: Path, output: Path, full: bool = False) -> None:
    """Build training-only neighbor features on common inputs, with no labels passed to generation."""
    cfg, val, _, _, evidence = frozen_inputs(root)
    target = shared(root, full)
    if file_sha256(ordinary) != ORDINARY_TEST:
        raise ValueError("Unexpected ordinary test export.")
    saved = pd.read_parquet(ordinary)
    if not saved.row_uid.is_unique:
        raise ValueError("Duplicate ordinary test predictions.")
    predictions = saved.set_index("row_uid").loc[target.row_uid]
    train = load_manifest(root / EQUAL / "publication", "original_train")
    groups = linked_groups(pd.concat([train, val, target], ignore_index=True), by_cod=True)
    if np.intersect1d(groups[:-len(target)], groups[-len(target):]).size:
        raise ValueError("Test leakage into B2 fit.")
    history = HistoryIndex.fit(train, cfg)
    counts = Counter()
    for votes in history.distributions:
        counts.update(votes)
    keys = model_phrases(target, cfg)
    neighborhoods = history._neighbors(list(keys.unique()))
    examples = []
    positions, identities = pd.factorize(
        pd.MultiIndex.from_arrays([target.text, keys, predictions.prediction]), sort=False
    )
    for text, key, raw in identities:
        similarity, _, votes, codes = neighborhoods[key]
        examples.append(dict(
            text=text, ordinary=sorted(_split_codes(raw, cfg.label_separator)), similarity=similarity,
            votes=[(sorted(s), v) for s, v in votes.items()], codes=codes,
        ))
    write_json(output / "history.json", dict(
        examples=examples, counts=[(sorted(s), n) for s, n in counts.items()], code_counts=history.label_counts,
        evidence=evidence, positions=positions.tolist(), full=full,
    ))
    print("Verified test", len(target), target.cod_key.nunique(), len(examples), flush=True)


def decode(root: Path, output: Path) -> None:
    """Generate A3 on shared test inputs only, and reuse exactly the validation likelihood pipeline."""
    cfg, _, _, _, evidence = frozen_inputs(root)
    data = json.loads((output / "history.json").read_text())
    inputs = data["examples"]
    indices, texts = pd.factorize(pd.Series([x["text"] for x in inputs]), sort=False)
    results = generate(root, cfg, texts.tolist(), 64, evidence)
    if evidence["checkpoint_sha256"] != EQUAL_WEIGHTS:
        raise ValueError("Unexpected B2 checkpoint.")
    counts = Counter({frozenset(s): v for s, v in data["counts"]})
    requests = []
    for item, i in zip(inputs, indices, strict=True):
        votes = Counter({frozenset(s): v for s, v in item["votes"]})
        neighbors = item["similarity"], 0, votes, Counter(item["codes"])
        r = proposals(results[i], frozenset(item["ordinary"]), neighbors, counts, Counter(data["code_counts"]))
        r["text"] = item["text"]
        for field in ("pool", "features", "hierarchy"):
            r[field] = r[field][:r["base"]]
        requests.append(r)
    write_json(output / "requests.json", dict(
        requests=requests, evidence=evidence, positions=data["positions"], full=data["full"],
    ))
    rescore(root, output)


def fit(root: Path, output: Path, validation: Path) -> None:
    """Refit B2 on all validation groups after fixing its operating point on cross-fitted predictions."""
    from experiments.publication_council import best_threshold

    cfg, val, _, _, _ = frozen_inputs(root)
    frozen = pd.read_parquet(validation / "validation.parquet")
    if not frozen.row_uid.equals(val.row_uid):
        raise ValueError("Mismatched validation rows.")
    data = json.loads((validation / "scored.json").read_text())
    test = json.loads((output / "scored.json").read_text())
    target = shared(root, test.get("full", False))
    requests = test["requests"]
    positions = np.asarray(test.get("positions", list(range(len(requests)))))
    if [requests[i]["text"] for i in positions] != target.text.tolist():
        raise ValueError("Mismatched shared inputs.")
    if any(test["evidence"][k] != data["evidence"][k] for k in ("hierarchy_weights", "ordinary_weights", "codec")):
        raise ValueError("Different scoring weights.")
    labels = [frozenset(_split_codes(s, cfg.label_separator)) for s in val.label]
    errors = np.array([frozenset(p) != y for p, y in zip(frozen.b2, labels, strict=True)])
    threshold = best_threshold(frozen.b2_confidence.to_numpy(), errors)
    weights = (1 / val.cod_key.map(val.cod_key.value_counts())).to_numpy()
    predictions, confidence = crossfit(
        data["requests"], np.asarray(data["indices"]), labels, weights, fold_ids(linked_groups(val, by_cod=True)),
        expand=False, external=requests,
    )
    scores = target[["row_uid"]].assign(
        b2=[sorted(predictions[i]) for i in positions], confidence=confidence[positions],
        a3=[requests[i]["pool"][0] for i in positions],
    )
    write_parquet(output / "b2.parquet", scores)
    write_json(output / "cutoff.json", dict(threshold=threshold))
    print("B2 fitted and shared predictions frozen.", flush=True)


def report(root: Path, output: Path, council: Path, summary: Path) -> None:
    """Evaluate equal review counts and donor-only thresholds on the same aligned held-out records."""
    from experiments.publication_council import matrix, review

    target = shared(root)
    predictions = pd.read_parquet(output / "b2.parquet")
    results = pd.read_parquet(council)
    if not results.row_uid.equals(load_manifest(root / COUNCIL, "test").reset_index(drop=True).row_uid):
        raise ValueError("Unexpected council output order.")
    results = results[results.row_uid.isin(target.row_uid)].reset_index(drop=True)
    if not predictions.row_uid.equals(target.row_uid) or not results.row_uid.equals(target.row_uid):
        raise ValueError("Incomplete paired outputs.")
    calibration = json.loads(summary.read_text())["calibration"]
    threshold = json.loads((output / "cutoff.json").read_text())["threshold"]
    arms = {
        "b2": (predictions.b2, predictions.confidence, threshold),
        "primary": (results.primary, results.primary_p, calibration["primary_p"]["threshold"]),
        "council": (results.primary, results.augmented_p, calibration["augmented_p"]["threshold"]),
        "majority": (results.majority, results.augmented_p, calibration["augmented_p"]["threshold"]),
    }
    truth = target.label.map(lambda x: frozenset(_split_codes(x, ",")))
    combined = {}
    for name, (codes, confidence, cutoff) in arms.items():
        errors = (codes.map(frozenset) != truth).to_numpy()
        info = dict(errors=int(errors.sum()), description_accuracy=float(1 - pd.Series(errors).groupby(
            target.cod_key
        ).mean().mean()))
        for pct in (5, 10, 20, 30, 40, 50):
            routed, counts = review(confidence.to_numpy(), errors, pct)
            info[str(pct)] = counts | matrix(routed, errors)
        if name != "majority":
            info["threshold"] = cutoff
            info["selected"] = matrix(confidence.to_numpy() < cutoff, errors)
        combined[name] = info
        print(name, info["errors"], info["20"], flush=True)
    write_json(output / "paired.json", dict(
        records=len(target), descriptions=int(target.cod_key.nunique()),
        largest=int(target.cod_key.value_counts().max()),
        arms=combined, council_sha256=file_sha256(council), b2_sha256=file_sha256(output / "b2.parquet"),
    ))


def main() -> None:
    """Run each stage in order in private storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--ordinary", type=Path)
    parser.add_argument("--full", action="store_true", help="Prepare the complete frozen decoder test.")
    parser.add_argument("--council", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--stage", choices=("prepare", "decode", "fit", "report"), required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        if not args.ordinary or args.output.exists():
            parser.error("Provide --ordinary and a fresh --output directory.")
        prepare(args.checkpoints, args.ordinary, args.output, args.full)
    elif args.stage == "decode":
        decode(args.checkpoints, args.output)
    elif args.stage == "fit" and args.validation:
        fit(args.checkpoints, args.output, args.validation)
    elif args.stage == "report" and args.council and args.summary:
        report(args.checkpoints, args.output, args.council, args.summary)
    else:
        parser.error("Fit requires --validation. Report requires --council and --summary.")


if __name__ == "__main__":
    main()
