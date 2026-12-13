"""Portable membership and frozen scoring contracts for local coder councils."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codllm.config import Config
from codllm.evaluation.artifacts import training_recipe
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.cli import checkpoint_digest
from codllm.evaluation.provenance import content_digest
from codllm.labels.registry import load_masterlist
from codllm.uncertainty import scored_inference

_INPUT = (
    "dataset_text_column",
    "training_input",
    "input_field_prefixes",
    "text_field_separator",
    "label_separator",
    "label_code_length",
    "label_harmonization_enabled",
    "label_standardization_enabled",
)
_SCORING = (
    "max_source_length",
    "max_target_length",
    "max_target_length_buffer",
    "max_label_count",
    "per_device_eval_batch_size",
    "model_task",
    "load_in_8bit",
    "torch_dtype",
)


@dataclass(frozen=True)
class MemberSpec:
    id: str
    checkpoint: Path
    training_contract: Path


@dataclass(frozen=True)
class Member(MemberSpec):
    settings: dict[str, Any]
    checkpoint_sha256: str
    weights_sha256: str
    resources_sha256: str
    contract_sha256: str
    curation: dict
    generation: dict

    def config(self) -> Config:
        return Config(hf_model=str(self.checkpoint), **self.settings)


@dataclass(frozen=True)
class CouncilManifest:
    path: Path
    council_id: str
    members: tuple[Member, ...]
    primary: str
    primary_detector: Path | None
    detector_sha256: str | None
    registry: frozenset[str] | None

    @property
    def separator(self) -> str:
        return self.members[0].settings["label_separator"]


def _curation(frozen: dict, directory: Path) -> dict:
    if not (
        frozen["label_harmonization_enabled"] or frozen["label_standardization_enabled"]
    ):
        return {}
    sidecar = directory / "processing_metadata.json"
    if not sidecar.exists():
        sidecar = Path(frozen["data_processed_dir"]) / (
            frozen["processed_filename"] + ".meta.json"
        )
    metadata = json.loads(sidecar.read_text())
    curation = {}
    if frozen["label_harmonization_enabled"]:
        harmonization = metadata["label_harmonization"]
        signature = harmonization["reference_file"]
        source = Path(signature["path"])
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (
            signature["size_bytes"],
            signature["mtime_ns"],
        ):
            raise ValueError("Masterlist differs from the frozen processing metadata.")
        curation.update(
            workbook=file_sha256(source),
            master_sheet=harmonization["masterlist_sheet_name"],
            transfer_sheet=harmonization["transfer_sheet_name"],
        )
    if frozen["label_standardization_enabled"]:
        for name in ("rules_file", "overrides_file"):
            sig = metadata["label_standardization"][name]
            curation[name] = sig["sha256"] if sig["exists"] else None
    return curation


def _member(
    spec: MemberSpec, *, pinned: Member | None = None, batch_size: int | None = None
) -> Member:
    checkpoint = spec.checkpoint.resolve()
    contract = spec.training_contract.resolve()
    if contract.is_dir():
        contract = contract / "contract.json"
    if contract.name != "contract.json" or not checkpoint.is_relative_to(
        contract.parent.parent
    ):
        raise ValueError(
            "Supply the checkpoint and publication contract from the same run."
        )
    frozen = json.loads(contract.with_name("effective_config.json").read_text())
    recipe = content_digest(training_recipe(frozen))
    if recipe != json.loads(contract.read_text())["training_recipe_digest"]:
        raise ValueError(
            "Effective configuration differs from the frozen training contract."
        )
    settings = {key: frozen[key] for key in (*_INPUT, *_SCORING)}
    if pinned:
        batch_size = pinned.generation["batch_size"]
    if batch_size is not None:
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Invalid frozen scoring batch size.")
        settings["per_device_eval_batch_size"] = batch_size
    if settings["model_task"] != "seq2seq" or settings["load_in_8bit"]:
        raise ValueError("Council members require local unquantized seq2seq models.")
    weights = sorted(
        (*checkpoint.glob("*.safetensors"), *checkpoint.glob("pytorch_model*.bin"))
    )
    if not weights:
        raise ValueError("Missing model weights.")
    weight_digest = content_digest([file_sha256(p) for p in weights])
    extras = {
        p.name: file_sha256(p)
        for p in sorted(checkpoint.iterdir())
        if p.is_file() and p.suffix in {".txt", ".tiktoken", ".vocab", ".spm", ".jinja"}
    }
    digest = checkpoint_digest(checkpoint)
    if pinned is None:
        curation = _curation(frozen, contract.parent)
        config = Config(hf_model=str(checkpoint), **settings)
        model, _ = scored_inference.load_frozen_coder(config)
        generation = scored_inference.generation_identity(
            config, model, checkpoint_sha256=digest
        )
    else:
        curation, generation = pinned.curation, pinned.generation
    return Member(
        spec.id,
        checkpoint,
        contract,
        settings,
        digest,
        weight_digest,
        content_digest(extras),
        file_sha256(contract),
        curation,
        generation,
    )


def _identity(data: dict) -> str:
    members = [
        {
            k: v
            for k, v in member.items()
            if k not in {"checkpoint", "training_contract"}
        }
        for member in data["members"]
    ]
    return content_digest(
        {
            key: data[key]
            for key in ("version", "primary", "registry", "detector_sha256")
        }
        | {"members": members}
    )


def create_council(
    path: Path,
    members: list[MemberSpec],
    primary: str,
    *,
    primary_detector: Path | None = None,
    registry: Path | None = None,
) -> CouncilManifest:
    path = path.resolve()
    ids = [m.id for m in members]
    if (
        len(ids) < 2
        or len(set(ids)) != len(ids)
        or primary not in ids
        or any(not x.strip() for x in ids)
    ):
        raise ValueError(
            "A council needs distinct member IDs and a named primary member."
        )
    if path.exists():
        raise FileExistsError(path)
    detector_identity = None
    if primary_detector:
        with zipfile.ZipFile(primary_detector) as bundle:
            detector_identity = json.loads(bundle.read("manifest.json"))["identity"]
    frozen = [
        _member(
            m, batch_size=detector_identity["batch_size"] if detector_identity else None
        )
        for m in members
    ]
    if len({m.weights_sha256 for m in frozen}) != len(frozen):
        raise ValueError("Duplicate model weights.")
    if any(any(m.settings[k] != frozen[0].settings[k] for k in _INPUT) for m in frozen):
        raise ValueError("Incompatible input or code-set contracts.")
    if any(m.curation != frozen[0].curation for m in frozen):
        raise ValueError("Incompatible training label curation.")
    if registry and frozen[0].curation.get("workbook") not in (
        None,
        file_sha256(registry),
    ):
        raise ValueError("Registry differs from the harmonization workbook.")
    codes = sorted(load_masterlist(registry)) if registry is not None else None
    if codes == []:
        raise ValueError("Registry contains no ICD10h codes.")
    detector_sha = None
    if primary_detector:
        expected = frozen[ids.index(primary)].generation
        if any(detector_identity.get(key) != value for key, value in expected.items()):
            raise ValueError(
                "Detector belongs to a different primary checkpoint or scoring policy."
            )
        detector_sha = file_sha256(primary_detector)
    rows = [
        vars(m)
        | {
            "checkpoint": os.path.relpath(m.checkpoint, path.parent),
            "training_contract": os.path.relpath(m.training_contract, path.parent),
        }
        for m in frozen
    ]
    data = {
        "version": 1,
        "members": rows,
        "primary": primary,
        "registry": codes,
        "detector_sha256": detector_sha,
        "primary_detector": os.path.relpath(primary_detector.resolve(), path.parent)
        if primary_detector
        else None,
    }
    data["council_id"] = _identity(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.link(stream.name, path)
    return load_council(path, verify_files=False)


def load_council(path: Path, *, verify_files: bool = True) -> CouncilManifest:
    path = path.resolve()
    data = json.loads(path.read_text())
    if data["version"] != 1 or data["council_id"] != _identity(data):
        raise ValueError("Council manifest identity or version differs.")
    members = []
    for row in data["members"]:
        m = Member(
            **(
                row
                | {
                    k: (path.parent / row[k]).resolve()
                    for k in ("checkpoint", "training_contract")
                }
            )
        )
        if verify_files and _member(m, pinned=m) != m:
            raise ValueError(f"Frozen artifacts changed for {m.id}.")
        members.append(m)
    detector = (
        (path.parent / data["primary_detector"]).resolve()
        if data["primary_detector"]
        else None
    )
    if bool(detector) != bool(data["detector_sha256"]):
        raise ValueError("Detector path and digest must be supplied together.")
    if verify_files and detector and file_sha256(detector) != data["detector_sha256"]:
        raise ValueError("Correctness detector changed.")
    codes = data["registry"]
    return CouncilManifest(
        path,
        data["council_id"],
        tuple(members),
        data["primary"],
        detector,
        data["detector_sha256"],
        frozenset(codes) if codes is not None else None,
    )
