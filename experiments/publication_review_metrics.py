"""Evaluate equal-label benefit and reviewer workload on the three frozen review queues."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import MultiLabelBinarizer

from codllm.evaluation.artifacts import load_manifest, write_json
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.metrics import _chapter_block_codes
from codllm.uncertainty.correctness import CorrectnessEstimator
from codllm.uncertainty.end_of_training import _split_codes
from experiments.publication_correctness import _read, attach_scores


def corrected_macro(
    pred: list[set[str]], gold: list[set[str]], orders: dict, slots: list[int]
) -> dict:
    """Replace whole sets in rank order and average F1 over all original reference-supported labels."""
    classes = sorted(set().union(*gold) | set().union(*pred))
    encoder = MultiLabelBinarizer(classes=classes, sparse_output=True).fit([[]])
    targets, emitted = encoder.transform(gold), encoder.transform(pred)
    reference = np.asarray(targets.sum(axis=0)).ravel()
    support = reference > 0
    hits = targets.multiply(emitted)
    pred_delta, hit_delta = targets - emitted, targets - hits
    curves = {}
    for method, order in orders.items():
        predicted = np.asarray(emitted.sum(axis=0)).ravel()
        correct = np.asarray(hits.sum(axis=0)).ravel()
        previous = 0
        points = []
        for reviewed in slots:
            batch = order[previous:reviewed]
            predicted += np.asarray(pred_delta[batch].sum(axis=0)).ravel()
            correct += np.asarray(hit_delta[batch].sum(axis=0)).ravel()
            points.append(
                float(
                    np.mean(
                        2 * correct[support] / (predicted[support] + reference[support])
                    )
                )
            )
            previous = reviewed
        curves[method] = points
    return {"reference_labels": int(support.sum()), "methods": curves}


def main() -> None:
    """Verify the original score and reference files and export aggregate measurements only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdouts", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = Path("docs/publication/reference")
    holds = _read(evidence / "holdout_correctness.json")["archives"]
    frontier = _read(evidence / "frontier_test.json")
    pilots = {
        r["archive"]: r
        for r in _read(evidence / "source_transfer_pilot_results.json")["runs"]
        if r["arm"] == "selected"
    }
    run = next(
        r
        for r in _read(evidence / "paired_bootstrap.json")["runs"]
        if r["id"] == frontier["run_id"]
    )
    results = {}
    for cohort, report in {"frontier": frontier, **holds}.items():
        internal = cohort == "frontier"
        directory = args.frontier if internal else args.holdouts / cohort
        publication = (
            Path(run["evidence"]["identity"]["best_model_checkpoint"]).parents[1]
            if internal
            else Path(pilots[cohort]["run_dir"])
        ) / "publication"
        scope = "test" if internal else "holdout"
        contract = (
            run["contract_sha256"] if internal else pilots[cohort]["contract_sha256"]
        )
        if file_sha256(publication / "contract.json") != contract:
            raise ValueError(f"Changed reference contract for {cohort}")
        cfg = _read(publication / "effective_config.json")
        frozen = load_manifest(publication, scope)
        seed = report["comparison"]["bootstrap"]["seed"]
        predictions = directory / (
            "test_predictions.parquet" if internal else f"predictions-{seed}.parquet"
        )
        data = attach_scores(frozen, predictions, report["predictions_sha256"])
        meta = _read(directory / ("scoring.json" if internal else "scores.json"))
        raw = attach_scores(
            frozen, directory / f"{scope}.parquet", meta["shards"][scope]
        )
        if not raw["prediction"].equals(data["prediction"]):
            raise ValueError("Raw emissions disagree.")
        if internal:
            estimator = CorrectnessEstimator.load(
                directory / "estimator", meta["generation"]
            )
            scores = estimator.predict(raw)
            if not np.allclose(
                scores["combined"], data["combined"], rtol=0, atol=1e-12
            ):
                raise ValueError("Frontier confidence replay changed.")
        else:
            scores = data[["combined", "decoder", "history", "boosted"]].copy()
        scores = scores.assign(
            entropy=-data["scaled_mean_entropy"],
            legacy_entropy=-raw["legacy_mean_entropy"],
        )

        @cache
        def codes(text: str, separator: str = cfg["label_separator"]) -> set[str]:
            """Parse one cached emission or reference."""
            return _split_codes(text, separator)

        pred = list(map(codes, data["prediction"]))
        gold = list(map(codes, data[cfg["dataset_label_column"]]))
        wrong = np.fromiter(
            (p != g for p, g in zip(pred, gold, strict=True)), dtype=bool
        )
        comp = report["comparison"]
        if (
            not np.array_equal(~wrong, data["exact_match"])
            or wrong.sum() != comp["errors"]
            or len(data) != comp["rows"]
        ):
            raise ValueError("Frozen correctness targets changed.")
        slots = [comp["benchmark_curve"][i]["reviewed_rows"] for i in range(0, 101, 10)]
        orders = {}
        methods = {}
        for name in scores:
            confidence = scores[name].to_numpy()
            if not np.isfinite(confidence).all():
                raise ValueError(f"Nonfinite {name} scores.")
            order = np.argsort(-confidence, kind="stable")[::-1]
            orders[name] = order
            cumulative = np.r_[0, np.cumsum(wrong[order])]
            if any(
                cumulative[q["reviewed_rows"]] / comp["errors"] != q["error_capture"]
                for q in comp["methods"][name]["capture_curve"]
            ):
                raise ValueError(
                    f"Queue for {name} does not match the published curve."
                )
            methods[name] = {
                "batch_error_yield": (
                    np.diff(cumulative[slots]) / np.diff(slots)
                ).tolist(),
                "average_precision": float(average_precision_score(wrong, -confidence)),
            }
        full = corrected_macro(pred, gold, orders, slots)
        block = corrected_macro(
            list(map(_chapter_block_codes, pred)),
            list(map(_chapter_block_codes, gold)),
            orders,
            slots,
        )
        results[cohort] = {
            "rows": len(data),
            "errors": int(wrong.sum()),
            "slots": slots,
            "scope": scope,
            "methods": methods,
            "full": full,
            "block": block,
            "predictions_sha256": report["predictions_sha256"],
        }
        print(f"Verified {cohort}: {len(data):,} records", flush=True)
    write_json(args.output, results)


if __name__ == "__main__":
    main()
