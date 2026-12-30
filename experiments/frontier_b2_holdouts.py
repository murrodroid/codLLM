"""Verify archive exclusions before fitting any B2 selector for Copenhagen or Amsterdam."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from codllm.evaluation.artifacts import load_manifest
from codllm.evaluation.campaign_analysis import file_sha256

ARCHIVES = {
    "amsterdam": (
        "amsterdam_1854_1926", "run-29834986_1", "3c07c8c850b48da683cc26b2b78954ac2a1d7056be8e7e628a60e2cc3633dcb3",
    ),
    "copenhagen": (
        "copenhagen_may2025", "run-29760677_1", "20c56b54272d6f920e38f81f654a44f45110d660d35c4254cb5810f963401b22",
    ),
}


def check_partitions(source: str, train: pd.DataFrame, val: pd.DataFrame, target: pd.DataFrame) -> None:
    """Reject fitting on the scored source. An archive can repeat wording seen elsewhere."""
    if set(target.source_id) != {source} or source in set(train.source_id) | set(val.source_id):
        raise ValueError("Held-out archive used during development or wrong archive selected.")
    if set(train.cod_key) & set(val.cod_key):
        raise ValueError("Validation descriptions in historical training.")
    uids = pd.concat([train.row_uid, val.row_uid, target.row_uid])
    if not uids.is_unique or uids.isna().any() or uids.eq("").any():
        raise ValueError("Repeated or missing original record identity.")


def check_contracts(root: Path, archive: str, hierarchy: Path | None) -> Path:
    """Pin the ordinary donor and require identical split digests for a proposed hierarchy run."""
    source, run, digest = ARCHIVES[archive]
    pub = root / "publication-v1/source-comparison/selected" / archive / run / "publication"
    if file_sha256(pub / "contract.json") != digest:
        raise ValueError("Archive donor contract changed.")
    manifests = json.loads((pub / "contract.json").read_text())["manifests"]
    names = ("original_train", "val", "holdout")
    if hierarchy:
        directory = hierarchy / "publication"
        settings = json.loads((directory / "effective_config.json").read_text())
        if (
            settings["hold_out_dataset"] != source or settings["icd10h_decoder_mode"] != "hierarchy"
            or settings["icd10h_depth_weights"] != [1] * 4 or settings["training_input"] != ["cod"]
        ):
            raise ValueError("Expected archive-excluded equal-weight hierarchy.")
        candidate = json.loads((directory / "contract.json").read_text())["manifests"]
        if any(manifests[n] != candidate.get(n) for n in names):
            raise ValueError("Original archive partitions changed.")
    return pub


def audit(root: Path, archive: str, hierarchy: Path | None) -> dict:
    """Audit the original partitions once both model contracts agree."""
    pub = check_contracts(root, archive, hierarchy)
    source = ARCHIVES[archive][0]
    names = ("original_train", "val", "holdout")
    train, val, target = (load_manifest(pub, n) for n in names)
    check_partitions(source, train, val, target)
    return dict(
        archive=archive, original_train=len(train), validation=len(val), holdout=len(target),
        holdout_inputs=int(target.text.nunique()), matched_hierarchy=hierarchy is not None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--archive", choices=ARCHIVES, required=True)
    parser.add_argument("--hierarchy", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoints, args.archive, args.hierarchy)))
