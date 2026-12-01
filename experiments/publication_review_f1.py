"""Score the unreviewed records and the full archive after simulated perfect review."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from codllm.evaluation.artifacts import load_manifest, write_json
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.metrics import _chapter_block_codes
from codllm.uncertainty.end_of_training import _split_codes
from experiments.publication_correctness import _read, attach_scores


def _micro_f1(matches: int, predicted: int, reference: int) -> float:
    """Pool code occurrences with the publication's zero-division convention."""
    denominator = predicted + reference
    return 2 * matches / denominator if denominator else 0.0


def review_f1_curves(
    rows: pd.DataFrame, label_column: str, separator: str, comparison: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Use the frozen queues and replace every reviewed prediction with its own complete reference set."""

    @cache
    def pair_counts(prediction: str, label: str) -> tuple[tuple[int, int, int], ...]:
        """Return matched, predicted and reference counts at each code resolution."""
        pred, gold = _split_codes(prediction, separator), _split_codes(label, separator)
        pairs = ((pred, gold), (_chapter_block_codes(pred), _chapter_block_codes(gold)))
        return tuple((len(p & g), len(p), len(g)) for p, g in pairs)

    n = len(rows)
    if not n or comparison["rows"] != n:
        raise ValueError("Frozen comparison and holdout row counts differ.")
    pairs = zip(
        rows["prediction"].fillna(""), rows[label_column].fillna(""), strict=True
    )
    counts = np.asarray([pair_counts(p, g) for p, g in pairs], dtype=np.int64)
    matched, predicted, reference = counts[:, 0].T
    wrong = 2 * matched != predicted + reference
    errors = int(wrong.sum())
    if errors != comparison["errors"] or not np.array_equal(
        ~wrong, rows["exact_match"]
    ):
        raise ValueError(
            "Regenerated code sets disagree with the frozen exact-match outcomes."
        )

    result = {}
    for method, confidence in (
        ("entropy", -rows["scaled_mean_entropy"]),
        ("combined", rows["combined"]),
    ):
        if not np.isfinite(confidence.to_numpy()).all():
            raise ValueError("Review confidence must be finite.")
        order = np.argsort(-confidence.to_numpy(), kind="stable")
        prefix = np.concatenate(
            (np.zeros_like(counts[:1]), counts[order].cumsum(axis=0))
        )
        prefix_errors = np.r_[0, wrong[order].cumsum()]
        curve = []
        for pct in range(0, 101, 10):
            budget = comparison["methods"][method]["capture_curve"][pct]
            reviewed = budget["reviewed_rows"]
            kept = n - reviewed
            if budget["review_percent"] != pct or not 0 <= kept <= n:
                raise ValueError("Invalid budget in the frozen comparison.")
            caught = errors - int(prefix_errors[kept])
            if (caught / errors if errors else None) != budget["error_capture"]:
                raise ValueError(
                    "Review order disagrees with the frozen error-capture curve."
                )
            point: dict[str, Any] = {
                "review_percent": pct,
                "reviewed_rows": reviewed,
                "unreviewed_rows": kept,
            }
            for i, level in enumerate(("full_code", "block")):
                tp, pred, gold = prefix[kept, i].tolist()
                reviewed_gold = int(prefix[-1, i, 2]) - gold
                point[level] = {
                    "unreviewed_micro_f1": _micro_f1(tp, pred, gold) if kept else None,
                    "whole_archive_micro_f1": _micro_f1(
                        tp + reviewed_gold, pred + reviewed_gold, gold + reviewed_gold
                    ),
                }
            curve.append(point)
        result[method] = curve
    return result


def main() -> None:
    """Recover the matched pilot scores from authenticated artifacts and export only aggregate curves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Private root containing the two scored pilot archives",
    )
    root = parser.parse_args().root
    evidence = Path("docs/publication/reference")
    comparison_path = evidence / "holdout_correctness.json"
    prior = _read(comparison_path)
    runs = {
        run["archive"]: run
        for run in _read(evidence / "source_transfer_pilot_results.json")["runs"]
        if run["arm"] == "selected" and run["completion_verified"]
    }
    if prior["scope"] != "holdout/full" or set(prior["archives"]) != {
        "belgium",
        "copenhagen",
    }:
        raise ValueError("Expected the two full-archive pilot comparisons.")
    archives = {}
    for name, report in prior["archives"].items():
        run = runs[name]
        publication = Path(run["run_dir"]) / "publication"
        identity = _read(root / name / "input.json")
        provenance = identity["provenance"]
        published_manifest = run["manifests"]["holdout"]
        config_path = publication / "effective_config.json"
        if (
            content_digest(identity) != report["score_contract"]
            or file_sha256(publication / "contract.json") != run["contract_sha256"]
            or run["contract_sha256"] != provenance["contract_sha256"]
            or provenance["holdout_manifest"] != {key: published_manifest[key] for key in ("rows", "digest")}
            or file_sha256(config_path) != provenance["effective_config_sha256"]
        ):
            raise ValueError(
                f"Frozen prediction or reference provenance changed for {name}."
            )
        cfg = _read(config_path)
        holdout = load_manifest(publication, "holdout")
        if (
            set(holdout["source_id"]) != {report["archive"]}
            or set(published_manifest["sources"]) != {report["archive"]}
            or cfg["hold_out_dataset"] != report["archive"]
        ):
            raise ValueError(f"Wrong held-out source for {name}.")
        predictions = root / name / f"predictions-{identity['seed']}.parquet"
        rows = attach_scores(
            holdout[["row_uid", cfg["dataset_label_column"]]],
            predictions,
            report["predictions_sha256"],
        )
        archives[name] = {
            "rows": len(rows),
            "predictions_sha256": report["predictions_sha256"],
            "holdout_manifest_digest": provenance["holdout_manifest"]["digest"],
            "methods": review_f1_curves(
                rows,
                cfg["dataset_label_column"],
                cfg["label_separator"],
                report["comparison"],
            ),
        }
    aggregate = {
        "scope": prior["scope"],
        "comparison_sha256": file_sha256(comparison_path),
        "archives": archives,
    }
    out = root / "holdout_review_f1.json"
    if out.exists() and _read(out) != aggregate:
        raise ValueError(f"Existing review F1 results differ at {out}.")
    write_json(out, aggregate)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
