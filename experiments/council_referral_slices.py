"""Diagnose the fixed 20% internal council queues without fitting or selecting any new policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from codllm.evaluation.artifacts import load_manifest, write_json
from codllm.evaluation.provenance import content_digest
from codllm.inference.council_manifest import load_council
from codllm.inference.council_run import replay_council
from codllm.uncertainty.correctness_features import exact_set_targets
from experiments.publication_council import donor_mask, review


def weights(confidence: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return original manifest-order flags and random-tie probabilities at the global cutoff."""
    flags, _ = review(confidence, errors, 20)
    boundary = confidence[flags].max()
    tied = confidence == boundary
    return flags, np.where(tied, flags[tied].mean(), flags.astype(float))


def describe(frame: pd.DataFrame, errors: np.ndarray, unanimous: np.ndarray) -> dict:
    """Summarize concentration and unanimous errors without identifiers."""
    keys = frame.cod_key.to_numpy()
    top = pd.Series(keys[errors]).value_counts()
    largest = keys == top.index[0] if len(top) else np.zeros(len(frame), dtype=bool)
    return dict(
        n=len(frame), descriptions=int(frame.cod_key.nunique()), errors=int(errors.sum()),
        error_descriptions=len(top), unanimous=int(unanimous.sum()), unanimous_errors=int((unanimous & errors).sum()),
        largest_error_group=int(largest.sum()), largest_errors=int((largest & errors).sum()),
        largest_unanimous_errors=int((largest & unanimous & errors).sum()), top5_errors=int(top.iloc[:5].sum()),
    )


def diagnostics(output: Path) -> dict:
    """Inspect calibration concentration and the unchanged global test review queues."""
    council = load_council(output / "council.json", verify_files=False)
    cfg = council.members[0].config()
    pub = council.members[0].training_contract.parent
    data = {}
    for split in ("calibration", "test"):
        frame = load_manifest(pub, split).reset_index(drop=True)
        decisions, evidence = replay_council(council, output / split)
        if evidence.attrs["input_sha256"] != content_digest([frame.row_uid.tolist(), frame.text.tolist()]):
            raise ValueError("Bundle has different model inputs.")
        if not decisions.row_id.equals(frame.row_uid):
            raise ValueError("Council row order differs from frozen manifest.")
        errors = ~exact_set_targets(frame.assign(prediction=decisions.primary_prediction), cfg)
        unanimous = decisions.exact_unanimous.to_numpy()
        if split == "calibration":
            fit = donor_mask(frame)
            for name, mask in (("fit", fit), ("sigmoid", ~fit)):
                data[name] = describe(frame[mask], errors[mask], unanimous[mask])
    result = pd.read_parquet(output.parent / "results.parquet")
    if not result.row_uid.equals(frame.row_uid) or not result.prediction.equals(decisions.primary_prediction):
        raise ValueError("Mismatched test predictions.")
    primary, wp = weights(result.primary_p.to_numpy(), errors)
    augmented, wa = weights(result.augmented_p.to_numpy(), errors)
    keys = frame.cod_key
    single = frame.label.map(lambda x: len(set(x.split(cfg.label_separator))) == 1).to_numpy()
    singleton = keys.map(keys.value_counts()).eq(1).to_numpy()
    largest = keys.eq(keys[errors].value_counts().index[0]).to_numpy()
    for name, mask in dict(
        all=np.ones(len(frame), dtype=bool), single_code=single, multi_code=~single, singleton=singleton,
        single_code_singleton=single & singleton, unanimous=unanimous, disagreement=~unanimous,
        largest_error_group=largest, other=~largest, low_primary_support=(result.vote_support <= 1 / 3).to_numpy(),
    ).items():
        info = describe(frame[mask], errors[mask], unanimous[mask])
        for method, flags, w in (("primary", primary, wp), ("augmented", augmented, wa)):
            caught = flags & errors & mask
            info[method] = dict(
                reviewed=int((flags & mask).sum()), caught=int(caught.sum()),
                descriptions=int(keys[caught].nunique()), expected_caught=float(w[errors & mask].sum()),
                expected_reviewed=float(w[mask].sum()),
            )
        info["exclusive_primary"] = int((mask & errors & primary & ~augmented).sum())
        info["exclusive_augmented"] = int((mask & errors & ~primary & augmented).sum())
        data[name] = info
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.output / "slices.json"
    if path.exists():
        raise FileExistsError(path)
    write_json(path, diagnostics(args.output))
