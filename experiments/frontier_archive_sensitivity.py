"""Bound label sensitivity after scoring. Keep the matching index on private storage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import secrets
import sys
from collections import Counter, defaultdict
from pathlib import Path


def token(salt: str, key: str) -> str:
    """Match normalized descriptions without exporting the source text."""
    return hashlib.sha256((salt + key).encode()).hexdigest()


def private_index(path: Path) -> dict:
    """Project an undecided CSV to a temporary salted lookup of whole current sets."""
    salt = secrets.token_hex(32)
    options = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Decision (keep / change / unsure)"].strip() or row["Corrected codes"].strip():
                raise ValueError("This sensitivity analysis requires the undecided CSV.")
            key = token(salt, row["Cause of death (normalized)"])
            options[key]
            if row["Current codes"] not in ("", "Excluded"):
                options[key].add(row["Current codes"])
    return dict(salt=salt, options={key: sorted(values) for key, values in options.items()})


def exclusion_index(path: Path) -> dict:
    """Keep only salted keys for descriptions with conflicting current code sets."""
    data = private_index(path)
    active = []
    for key, values in data["options"].items():
        sets = {frozenset(c.strip() for c in value.split(",") if c.strip()) for value in values}
        if len(sets) > 1:
            active.append(key)
    return dict(salt=data["salt"], active=sorted(active), csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def sensitivity(index: dict, train, hold, separator: str, predictions: dict, labels: list) -> dict:
    """Vary one current reference set per disputed key, keeping all fitted quantities fixed."""
    from codllm.uncertainty.end_of_training import _split_codes

    lookup = index["options"]
    keys = set(hold.cod_key)
    listed = {key: lookup.get(token(index["salt"], key)) for key in keys}
    listed = {key: values for key, values in listed.items() if values is not None}
    active = {
        key: {frozenset(_split_codes(value, ",")) for value in values}
        for key, values in listed.items() if len(values) > 1
    }
    if any(len(values) < 2 for values in active.values()):
        raise ValueError("The disagreement index contains equivalent sets.")
    counts = defaultdict(Counter)
    for key, label in zip(train.cod_key, train.label, strict=True):
        if key in active:
            counts[key][frozenset(_split_codes(label, separator))] += 1
    modes = {}
    for key, counter in counts.items():
        top = counter.most_common(2)
        if (len(top) == 1 or top[0][1] > top[1][1]) and top[0][0] in active[key]:
            modes[key] = top[0][0]
    groups = defaultdict(list)
    listed_rows = 0
    for i, key in enumerate(hold.cod_key):
        listed_rows += int(key in listed)
        if key in active:
            groups[key].append(i)
    metrics = {}
    per_key = {}
    for name, preds in predictions.items():
        correct = sum(p == y for p, y in zip(preds, labels, strict=True))
        covered = outside = gained = lost = low = high = 0
        per_key[name] = {}
        for key, indices in groups.items():
            freq = Counter(preds[i] for i in indices)
            matches = {option: freq[option] for option in active[key]}
            current = sum(preds[i] == labels[i] for i in indices)
            per_key[name][key] = {option: n - current for option, n in matches.items()}
            covered += len(indices) - current
            outside += len(indices) - sum(matches.values())
            low += min(matches.values()) - current
            high += max(matches.values()) - current
            if key in modes:
                gained += sum(preds[i] == modes[key] != labels[i] for i in indices)
                lost += sum(preds[i] == labels[i] != modes[key] for i in indices)
        metrics[name] = dict(
            correct=correct, errors_on_disputes=covered, predictions_outside_options=outside,
            min_correct=correct + low, max_correct=correct + high, train_mode_correct=correct + gained - lost,
            gained=gained, lost=lost,
        )
    for name, result in metrics.items():
        diff = result["correct"] - metrics["ordinary"]["correct"]
        for field, bound in (("min", min), ("max", max)):
            result[f"{field}_delta_vs_ordinary"] = diff + sum(
                bound(amount - per_key["ordinary"][key][label] for label, amount in values.items())
                for key, values in per_key[name].items()
            )
    return dict(
        listed_keys=len(lookup), active_keys=sum(len(v) > 1 for v in lookup.values()),
        matched_listed_keys=len(listed), listed_rows=listed_rows, matched_active_keys=len(groups),
        active_rows=sum(map(len, groups.values())), train_mode_keys=len(modes),
        train_mode_rows=sum(len(groups[k]) for k in modes),
        train_mode_changed=sum(labels[i] != mode for k, mode in modes.items() for i in groups[k]),
        references_outside_options=sum(labels[i] not in active[k] for k, ix in groups.items() for i in ix),
        methods=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--keys-only", action="store_true", help="Export only the active keys for holdout exclusion.")
    args = parser.parse_args()
    json.dump(exclusion_index(args.csv) if args.keys_only else private_index(args.csv), sys.stdout)
