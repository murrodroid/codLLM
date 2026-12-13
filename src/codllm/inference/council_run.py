"""Sequential local inference and owner-private, replayable prediction bundles."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from codllm.evaluation.artifacts import write_json, write_parquet
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.provenance import content_digest
from codllm.inference.council import (
    parse_evidence,
    select_disagreements,
    summarize_votes,
)
from codllm.inference.council_manifest import (
    CouncilManifest,
    Member,
    MemberSpec,
    create_council,
    load_council,
)
from codllm.inference.io import RECORD_ID_COLUMN, load_inference_inputs
from codllm.uncertainty import scored_inference
from codllm.uncertainty.correctness import CorrectnessEstimator


def _score_member(
    manifest: CouncilManifest, member: Member, inputs: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    cfg = member.config()
    model, tokenizer = scored_inference.load_frozen_coder(cfg)
    identity = scored_inference.generation_identity(
        cfg, model, checkpoint_sha256=member.checkpoint_sha256
    )
    if identity != member.generation:
        raise ValueError(f"Scoring policy changed for {member.id}.")
    frame = scored_inference.score_frame(cfg, model, tokenizer, inputs)
    if not frame.index.equals(inputs.index):
        raise ValueError(f"{member.id} returned misaligned scores.")
    if member.id == manifest.primary and manifest.primary_detector:
        detector = CorrectnessEstimator.load(
            manifest.primary_detector, expected_identity=identity
        )
        queries = frame.assign(
            **{cfg.dataset_text_column: inputs[cfg.dataset_text_column]}
        )
        frame["primary_p"] = detector.predict(queries)["combined"]
    return frame, identity


def score_council(
    manifest: CouncilManifest, inputs: pd.DataFrame, *, id_column: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frozen = load_council(manifest.path)
    if frozen.council_id != manifest.council_id:
        raise ValueError("Council changed after loading.")
    text_column = frozen.members[0].settings["dataset_text_column"]
    inputs = inputs.reset_index(drop=True)
    ids = inputs[id_column]
    if (
        inputs.empty
        or ids.isna().any()
        or ids.astype(str).str.strip().eq("").any()
        or ids.astype(str).duplicated().any()
    ):
        raise ValueError("Council input requires one unique nonempty ID per row.")
    if not inputs[text_column].map(lambda x: isinstance(x, str)).all():
        raise ValueError("Council input requires model-ready text strings.")
    ids = ids.astype(str)
    input_identity = content_digest([ids.tolist(), inputs[text_column].tolist()])
    frames, identities = [], {}
    for member in frozen.members:
        scores, identities[member.id] = _score_member(frozen, member, inputs)
        frames.append(
            scores.assign(row_id=ids, member_id=member.id, council_id=frozen.council_id)
        )
    # Stable sort interleaves the members of each row in the manifest's order.
    votes = pd.concat(frames).sort_index(kind="stable").reset_index(drop=True)
    evidence = parse_evidence(votes, frozen)
    decisions = summarize_votes(votes, frozen)
    evidence.attrs.update(generation=identities, input_sha256=input_identity)
    return decisions, evidence


def predict_bundle(
    manifest: CouncilManifest, inputs: pd.DataFrame, directory: Path, *, id_column: str
) -> None:
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    decisions, evidence = score_council(manifest, inputs, id_column=id_column)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir(mode=0o700)
        files = {}
        for name, frame in (("members", evidence), ("decisions", decisions)):
            path = stage / f"{name}.parquet"
            write_parquet(path, frame)
            files[name] = file_sha256(path)
        write_json(
            stage / "index.json",
            {
                "version": 1,
                "council_id": manifest.council_id,
                "files": files,
                "rows": len(decisions),
                **evidence.attrs,
            },
        )
        if directory.exists():
            raise FileExistsError(directory)
        stage.rename(directory)


def replay_council(
    manifest: CouncilManifest, directory: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = json.loads((directory / "index.json").read_text())
    if index["version"] != 1 or index["council_id"] != manifest.council_id:
        raise ValueError("Prediction bundle belongs to another council or version.")
    for name in ("members", "decisions"):
        if index["files"][name] != file_sha256(directory / f"{name}.parquet"):
            raise ValueError(f"Changed council bundle artifact: {name}.")
    evidence = pd.read_parquet(directory / "members.parquet")
    if any(evidence.attrs.get(k) != index[k] for k in ("input_sha256", "generation")):
        raise ValueError("Bundle index differs from the scored evidence.")
    decisions = summarize_votes(evidence, manifest)
    saved = pd.read_parquet(directory / "decisions.parquet")
    if decisions.to_json(orient="records", double_precision=15) != saved.to_json(
        orient="records", double_precision=15
    ):
        raise ValueError("Saved decisions differ from member votes.")
    if len(decisions) != index["rows"] or set(index["generation"]) != {
        m.id for m in manifest.members
    }:
        raise ValueError("Incomplete bundle membership.")
    for member in manifest.members:
        if index["generation"][member.id] != member.generation:
            raise ValueError(f"Generation identity differs for {member.id}.")
    evidence.attrs.update(
        input_sha256=index["input_sha256"], generation=index["generation"]
    )
    return decisions, evidence


def council_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="python -m codllm.inference council")
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser(
        "create", help="Freeze selected checkpoints and their training contracts"
    )
    create.add_argument(
        "--member",
        nargs=3,
        action="append",
        required=True,
        metavar=("ID", "CHECKPOINT", "CONTRACT"),
    )
    create.add_argument("--primary", required=True)
    create.add_argument("--primary-detector", type=Path)
    create.add_argument(
        "--registry",
        type=Path,
        help="Optional masterlist for validating every emitted code",
    )
    create.add_argument("--out", type=Path, required=True)
    predict = commands.add_parser(
        "predict", help="Score model-ready inputs and publish a private bundle"
    )
    predict.add_argument("--manifest", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--id-column", default=RECORD_ID_COLUMN)
    predict.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser(
        "inspect", help="Print decisions and attributed member evidence as JSONL"
    )
    inspect.add_argument("--manifest", type=Path, required=True)
    inspect.add_argument("--bundle", type=Path, required=True)
    inspect.add_argument(
        "--kind", choices=("all", "exact", "block_only", "no_majority"), default="exact"
    )
    inspect.add_argument(
        "--block", help="Require a block shared by all members, e.g. A23"
    )
    args = parser.parse_args(argv)
    if args.action == "create":
        specs = [
            MemberSpec(name, Path(checkpoint), Path(contract))
            for name, checkpoint, contract in args.member
        ]
        result = create_council(
            args.out,
            specs,
            args.primary,
            primary_detector=args.primary_detector,
            registry=args.registry,
        )
        print(result.council_id)
        return
    manifest = load_council(args.manifest, verify_files=False)
    if args.action == "predict":
        frame = load_inference_inputs(
            args.input,
            manifest.members[0].settings["dataset_text_column"],
            strict_id=args.id_column,
        )
        predict_bundle(manifest, frame, args.out, id_column=args.id_column)
        return
    decisions, evidence = replay_council(manifest, args.bundle)
    decisions, evidence = select_disagreements(
        decisions, evidence, kind=args.kind, block=args.block
    )
    groups = {key: group for key, group in evidence.groupby("row_id", sort=False)}
    for row in decisions.to_dict("records"):
        row["members"] = json.loads(
            groups[row["row_id"]].to_json(orient="records", double_precision=15)
        )
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))
