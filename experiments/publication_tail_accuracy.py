"""Summarize exact-match accuracy on rare-code validation records from frozen Phase 1 artifacts."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest


def cohorts(labels: pd.Series, counts: dict[str, int]) -> list[tuple[dict[str, int], pd.Series]]:
    """Include every code tied at the nearest-rank cutoff and count each eligible row once."""
    frequencies = sorted(counts.get(code, 0) for code in {code for row in labels for code in row})
    rarest = labels.map(lambda codes: min((counts.get(code, 0) for code in codes), default=math.inf))
    result = []
    for percent in (5, 10, 25, 50):
        cutoff = frequencies[math.ceil(len(frequencies) * percent / 100) - 1]
        mask = rarest <= cutoff
        result.append(
            (
                {
                    "percent": percent,
                    "max_training_rows": cutoff,
                    "codes": sum(freq <= cutoff for freq in frequencies),
                    "rows": int(mask.sum()),
                },
                mask,
            )
        )
    result.append(
        ({"percent": 100, "codes": len(frequencies), "rows": len(labels)}, pd.Series(True, index=labels.index))
    )
    return result


def summarize(ledger: Path) -> dict[str, Any]:
    """Verify the reviewed artifacts, align the cohorts and recover exact-match numerators."""
    reference = None
    results = []
    for run in json.loads(ledger.read_text())["runs"]:
        if run["input"] != "cod" or run["patience"] != 20:
            continue
        evidence = run["evidence"]
        path = Path(evidence["prediction_path"])
        if file_sha256(path) != evidence["prediction_sha256"]:
            raise ValueError(f"Prediction checksum differs for {run['id']}")
        frame = align_predictions(pd.read_parquet(path), reference)
        directory = next(parent for parent in path.parents if parent.name == "publication")
        contract = directory / "contract.json"
        if file_sha256(contract) != run["contract_sha256"]:
            raise ValueError(f"Frozen contract differs for {run['id']}")
        train_digest = json.loads(contract.read_text())["manifests"]["original_train"]["digest"]
        if reference is None:
            reference = frame
            original_train = train_digest
            exposure = json.loads((directory / "reference.json").read_text())["reference"]
            if content_digest({**exposure, "fingerprint": ""}) != evidence["identity"]["reference_fingerprint"]:
                raise ValueError("Frozen exposure inventory differs from the selected reference")
            slices = cohorts(frame["labels"], exposure["label_counts"])
        if train_digest != original_train:
            raise ValueError("Original training cohorts differ")
        correct = frame["labels"] == frame["predictions"]
        if not math.isclose(correct.mean(), run["metrics"]["exact_match"]["estimate"], abs_tol=1e-12):
            raise ValueError(f"Overall accuracy differs for {run['id']}")
        results.append({"id": run["id"], **run["recipe"], "correct": [int(correct[mask].sum()) for _, mask in slices]})
    expected = {(f, s, p) for f in (0, 450) for s in (0.3, 0.6) for p in (4, 48)}
    if len(results) != len(expected) or {(r["floor"], r["synthesis"], r["pretraining"]) for r in results} != expected:
        raise ValueError("Expected the complete COD-only patience-20 interaction grid")
    return {
        "scope": "selected/val",
        "metric": "record_exact_match",
        "original_train_digest": original_train,
        "cohorts": [description for description, _ in slices],
        "runs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.ledger), indent=2) + "\n")
