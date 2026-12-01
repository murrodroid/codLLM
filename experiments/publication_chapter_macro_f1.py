"""Recover chapter macro F1 for the COD-only patience-20 interaction grid."""

import argparse
import json
from pathlib import Path

import pandas as pd

from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.metrics import _hierarchy_truncated_codes, _macro_precision_recall_f1


def chapter_scores(ledger: Path) -> dict[str, dict[str, str | float]]:
    """Score paired validation predictions with the training scorer's one-character grouping."""
    reference = None
    results = {}
    for run in json.loads(ledger.read_text())["runs"]:
        if run["input"] != "cod" or run["patience"] != 20:
            continue
        evidence = run["evidence"]
        path = Path(evidence["prediction_path"])
        if evidence["identity"]["scope"] != "selected/val" or file_sha256(path) != evidence["prediction_sha256"]:
            raise ValueError(f"Selected validation prediction evidence differs for {run['id']}")
        frame = align_predictions(pd.read_parquet(path), reference)
        if reference is None:
            reference = frame
            labels = _hierarchy_truncated_codes(frame["labels"].map(set).tolist(), 1)
        predictions = _hierarchy_truncated_codes(frame["predictions"].map(set).tolist(), 1)
        results[run["id"]] = {
            "prediction_sha256": evidence["prediction_sha256"],
            "chapter_macro_f1": _macro_precision_recall_f1(predictions, labels)["macro_f1"],
        }
    if len(results) != 8:
        raise ValueError("Expected eight selected COD-only patience-20 predictions")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(chapter_scores(args.ledger), indent=2) + "\n")
