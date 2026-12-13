"""One vote per registered member at full-code and three-character block resolution."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from operator import itemgetter
from typing import Literal

import pandas as pd

from codllm.inference.council_manifest import CouncilManifest
from codllm.inference.decoding import parse_model_output
from codllm.metrics import _chapter_block_codes


def parse_evidence(evidence: pd.DataFrame, manifest: CouncilManifest) -> pd.DataFrame:
    """Preserve raw tokens and report parse failures without counting partial votes."""
    result = evidence.copy()
    parsed = {}
    for raw in result["prediction"].unique():
        if not isinstance(raw, str):
            raise TypeError("Missing or non-text council emission.")
        item = parse_model_output(raw, manifest.separator)
        codes = {code.code for code in item.parsed.codes} if item.parsed else set()
        invalid = set(item.invalid_codes)
        if manifest.registry is not None:
            invalid.update(codes - manifest.registry)
            codes.intersection_update(manifest.registry)
        tokens = {x.strip() for x in raw.split(manifest.separator) if x.strip()}
        parsed[raw] = (sorted(tokens), sorted(codes), sorted(invalid))
    for i, key in enumerate(("raw_tokens", "valid_codes", "invalid_tokens")):
        result[key] = result["prediction"].map(
            {raw: fields[i] for raw, fields in parsed.items()}
        )
    return result


def _histogram(counts: Counter, key: str) -> list[dict]:
    return [
        {key: list(value) if isinstance(value, tuple) else value, "votes": count}
        for value, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    ]


def summarize_votes(evidence: pd.DataFrame, manifest: CouncilManifest) -> pd.DataFrame:
    ids = [m.id for m in manifest.members]
    n = len(ids)
    if evidence.empty or not evidence["council_id"].eq(manifest.council_id).all():
        raise ValueError("Empty evidence or mixed council identities.")
    if (
        evidence["row_id"].isna().any()
        or evidence["row_id"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Every vote requires a row ID.")
    if (
        evidence.duplicated(["row_id", "member_id"]).any()
        or not evidence.member_id.isin(ids).all()
    ):
        raise ValueError("Unknown or duplicate member vote.")
    frame = parse_evidence(evidence, manifest)
    row_positions = pd.factorize(frame["row_id"], sort=False)[0]
    columns = ["row_id", "member_id", "prediction", "valid_codes", "invalid_tokens"]
    records = frame.iloc[row_positions.argsort(kind="stable")][columns].itertuples(
        index=False, name=None
    )
    rows = []
    for row_id, group in groupby(records, key=itemgetter(0)):
        sets = {}
        raw_primary = None
        for _, member, raw, codes, invalid in group:
            sets[member] = tuple(codes) if not invalid else ()
            if member == manifest.primary:
                raw_primary = raw
        if len(sets) != n:
            raise ValueError(f"Incomplete council for row {row_id}.")
        full = Counter(s for s in sets.values() if s)
        blocks = {
            k: tuple(sorted(_chapter_block_codes(set(v)))) for k, v in sets.items()
        }
        block_sets = Counter(s for s in blocks.values() if s)
        code_counts = Counter(c for s in sets.values() for c in s)
        block_counts = Counter(b for s in blocks.values() for b in s)
        majority = next((list(s) for s, count in full.items() if count * 2 > n), None)
        rows.append(
            {
                "row_id": row_id,
                "council_id": manifest.council_id,
                "primary_prediction": raw_primary,
                "majority": majority,
                "needs_review": majority is None,
                "member_count": n,
                "invalid_members": sum(not s for s in sets.values()),
                "exact_unanimous": n in full.values(),
                "block_unanimous": n in block_sets.values(),
                "common_codes": sorted(c for c in code_counts if code_counts[c] == n),
                "common_blocks": sorted(
                    b for b in block_counts if block_counts[b] == n
                ),
                "primary_exact_support": full[sets[manifest.primary]] / n,
                "primary_block_support": block_sets[blocks[manifest.primary]] / n,
                "set_votes": _histogram(full, "codes"),
                "code_votes": _histogram(code_counts, "code"),
                "block_votes": _histogram(block_counts, "block"),
            }
        )
    return pd.DataFrame(rows)


def select_disagreements(
    decisions: pd.DataFrame,
    evidence: pd.DataFrame,
    *,
    kind: Literal["all", "exact", "block_only", "no_majority"] = "exact",
    block: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    masks = {
        "all": pd.Series(True, index=decisions.index),
        "exact": ~decisions.exact_unanimous,
        "block_only": decisions.block_unanimous & ~decisions.exact_unanimous,
        "no_majority": decisions.needs_review,
    }
    if kind not in masks:
        raise ValueError(f"Unknown disagreement filter {kind!r}.")
    mask = masks[kind]
    if block is not None:
        mask = mask & decisions.common_blocks.map(lambda values: block in values)
    selected = decisions.loc[mask]
    keys = ["council_id", "row_id"]
    return selected, evidence.merge(
        selected[keys], on=keys, validate="many_to_one", sort=False
    )
