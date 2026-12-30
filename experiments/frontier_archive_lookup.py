"""Replay C1b assuming every disputed phrase has a binding, correct lookup at inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from codllm.evaluation.artifacts import write_json
from codllm.evaluation.campaign_analysis import read_selected
from codllm.uncertainty.correctness_features import HistoryIndex, exact_set_targets, feature_frame
from codllm.uncertainty.end_of_training import _split_codes
from experiments.frontier_archive_review import scored_inputs
from experiments.frontier_archive_sensitivity import token
from experiments.frontier_b2_holdouts import ARCHIVES
from experiments.frontier_round_methods import BUDGETS, direct
from experiments.publication_council import review


def residual_review(scores: np.ndarray, errors: np.ndarray, covered: np.ndarray) -> dict:
    """Keep the original record budgets, skipping records automatically resolved by lookup."""
    result = {}
    eligible = np.flatnonzero(~covered)
    order = eligible[np.argsort(-scores[eligible], kind="stable")]
    for pct in BUDGETS:
        routed, stats = review(scores, errors, pct)
        size = min(stats["reviewed"], len(order))
        captured = int(errors[order[-size:]].sum()) if size else 0
        result[str(pct)] = dict(
            original_tp=stats["caught"], original_disputed_tp=int((routed & errors & covered).sum()),
            reviewed=size, residual_tp=captured, remaining_errors=int(errors[eligible].sum()) - captured,
        )
    return result


def simulate(root: Path, city: str, scores: Path, index: Path) -> dict:
    """Reproduce the ordinary queue independently and evaluate coverage after freezing scores."""
    cfg, digest, train, val, hold, _ = scored_inputs(root, city, scores)
    val = val.sort_values("row_uid").reset_index(drop=True)
    history = HistoryIndex.fit(train, cfg)
    weights = (1 / val.cod_key.map(val.cod_key.value_counts())).to_numpy()
    confidence = direct(
        feature_frame(val, cfg, history).to_numpy(float), exact_set_targets(val, cfg), weights,
        feature_frame(hold, cfg, history).to_numpy(float),
    )
    errors = ~exact_set_targets(hold, cfg)
    known = hold.cod_key.isin(train.cod_key).to_numpy()
    del history, train, val
    data = json.loads(index.read_text())
    active = {k for k in hold.cod_key.unique() if len(data["options"].get(token(data["salt"], k), [])) > 1}
    covered = hold.cod_key.isin(active).to_numpy()
    counts = hold.cod_key[errors & covered].value_counts()
    pub = root / "publication-v1/source-comparison/selected" / city / ARCHIVES[city][1] / "publication"
    previous, meta = read_selected(pub / "predictions/holdout/full/selected.json")
    if not previous.row_uid.is_unique or set(previous.row_uid) != set(hold.row_uid):
        raise ValueError("Selected rows differ from replay.")
    previous = previous.set_index("row_uid").loc[hold.row_uid]
    changed = gained = lost = 0
    for old, label, new, ref in zip(previous.predictions, previous.labels, hold.prediction, hold.label, strict=True):
        gold = _split_codes(ref, cfg.label_separator)
        if set(label) != gold:
            raise ValueError("Selected labels differ from replay.")
        emitted = _split_codes(new, cfg.label_separator)
        changed += int(set(old) != emitted)
        gained += int(set(old) != gold == emitted)
        lost += int(set(old) == gold != emitted)
    return dict(
        city=city, checkpoint=digest, selected_sha256=meta["selected_sha256"], replay_changed=changed,
        replay_gained=gained, replay_lost=lost, rows=len(hold), errors=int(errors.sum()),
        disputed_rows=int(covered.sum()), disputed_errors=int((errors & covered).sum()),
        familiar_disputed_errors=int((known & errors & covered).sum()),
        top_disputed_errors={str(n): int(counts.iloc[:n].sum()) for n in (1, 5, 10)},
        c1b=residual_review(confidence, errors, covered),
    )


def main() -> None:
    """Write aggregate counts for a perfect dictionary and fixed manual-review capacity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, choices=ARCHIVES)
    for name in ("checkpoints", "scores", "disagreements", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, simulate(args.checkpoints, args.archive, args.scores, args.disagreements))
    print("Completed", args.archive, flush=True)


if __name__ == "__main__":
    main()
