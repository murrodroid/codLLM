"""Generate and fit B2 and C1d only after checking both archive-specific model contracts."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from codllm.config import Config
from codllm.evaluation.artifacts import write_json
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.cli import checkpoint_digest
from codllm.evaluation.splitting import linked_groups
from codllm.uncertainty.correctness_features import HistoryIndex, exact_set_targets, model_phrases
from codllm.uncertainty.end_of_training import _split_codes
from experiments.frontier_b2_holdouts import check_contracts
from experiments.frontier_rerank import crossfit, fold_ids, proposals
from experiments.frontier_round_methods import direct, hierarchy_features
from experiments.publication_frontier_rerank import score_request_paths
from experiments.publication_frontier_search import generate_checkpoint


def selected(root: Path, city: str, hierarchy: Path, interim_step: int | None = None) -> tuple[Path, dict]:
    """Require a final export unless a specific validation-best interim snapshot was requested."""
    check_contracts(root, city, hierarchy)
    pub = hierarchy / "publication"
    if interim_step is not None:
        checkpoint = hierarchy / "finetune" / f"checkpoint-{interim_step}"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        original = Path(state["best_model_checkpoint"])
        if (
            state["global_step"] != interim_step or state["best_global_step"] != interim_step
            or original.name != checkpoint.name or original.parent.name != "finetune"
            or original.parent.parent.resolve() != pub.resolve().parent
        ):
            raise ValueError("Interim weights do not match the validation-best step and run.")
        tokenizer = json.loads((checkpoint / "tokenizer_config.json").read_text())
        return checkpoint, dict(
            interim_step=interim_step, epoch=state["epoch"], codec=tokenizer["icd10h_decoder_sha256"],
            hierarchy_contract=file_sha256(pub / "contract.json"), hierarchy_weights=checkpoint_digest(checkpoint),
        )
    path = pub / "predictions/holdout/full/selected.json"
    identity = json.loads(path.read_text())["identity"]
    checkpoint = Path(identity["best_model_checkpoint"])
    if (
        identity["scope"] != "holdout/full" or identity["icd10h_decoder_mode"] != "hierarchy"
        or checkpoint.parent.resolve() != (hierarchy / "finetune").resolve()
        or not checkpoint.name.startswith("checkpoint-")
    ):
        raise ValueError("Selected hierarchy checkpoint is outside the matched run.")
    return checkpoint, dict(
        codec=identity["icd10h_decoder_fingerprint"], selected=file_sha256(path),
        hierarchy_contract=file_sha256(pub / "contract.json"), hierarchy_weights=checkpoint_digest(checkpoint),
    )


def compressed(frame: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, list[tuple]]:
    """Pool only identical text, training-history queries and emissions, preserving record counts."""
    keys = pd.MultiIndex.from_arrays([frame.text, model_phrases(frame, cfg), frame.prediction])
    indices, unique = pd.factorize(keys, sort=False)
    return indices, unique.tolist()


def generate_candidates(
    root: Path, city: str, hierarchy: Path, path: Path, cfg: Config, digest: str, train: pd.DataFrame,
    validation: pd.DataFrame, holdout: pd.DataFrame, interim_step: int | None = None,
) -> None:
    """Save private A3 requests for the two partitions without consulting their reference labels."""
    if path.exists():
        raise FileExistsError(path)
    checkpoint, evidence = selected(root, city, hierarchy, interim_step)
    cfg.device = torch.device("cuda")
    cfg.icd10h_decoder_mode = "hierarchy"
    cfg.icd10h_depth_weights = [1.0] * 4
    history = HistoryIndex.fit(train, cfg)
    frequencies = Counter()
    for votes in history.distributions:
        frequencies.update(votes)
    data = {"identity": evidence}
    for split, frame in (("holdout", holdout), ("validation", validation)):
        _, unique = compressed(frame, cfg)
        ids, texts = pd.factorize(pd.Series([text for text, _, _ in unique]), sort=False)
        print("Decoding", city, split, len(texts), flush=True)
        details = evidence.copy()
        reference = generate_checkpoint(checkpoint, cfg, texts[:64].tolist(), 64, evidence.copy())
        parts = path.parent / f"{path.name}-{split}-parts" if len(texts) > 8192 else None
        results = generate_checkpoint(checkpoint, cfg, texts.tolist(), 64, details, batch_mask=True, parts=parts)
        if reference != results[:64]:
            raise ValueError("Batched mask changed the reference search.")
        print("Verified reference search", city, split, len(reference), flush=True)
        if details["checkpoint_sha256"] != evidence["hierarchy_weights"]:
            raise ValueError("Hierarchy changed during search.")
        neighbors = history._neighbors(list(dict.fromkeys(key for _, key, _ in unique)))
        requests = []
        for (text, key, emitted), i in zip(unique, ids, strict=True):
            ordinary = frozenset(_split_codes(emitted, cfg.label_separator))
            item = proposals(results[i], ordinary, neighbors[key], frequencies, history.label_counts)
            for field in ("pool", "features", "hierarchy"):
                item[field] = item[field][:item["base"]]
            item.update(text=text, key=key, greedy=list(results[i].greedy))
            requests.append(item)
        bundle = dict(requests=requests, evidence=details)
        score_request_paths(cfg, bundle, evidence["codec"], {"ordinary": Path(cfg.hf_model)})
        if details["ordinary_weights"] != digest:
            raise ValueError("Ordinary model changed during scoring.")
        data[split] = bundle
    write_json(path, data)


def aligned(
    frame: pd.DataFrame, cfg: Config, bundle: dict, digest: str, identity: dict,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Verify every request against freshly joined ordinary outputs and verified model identities."""
    details = bundle["evidence"]
    if details["ordinary_weights"] != digest or any(details[k] != v for k, v in identity.items()):
        raise ValueError("Wrong scoring lineage.")
    requests = bundle["requests"]
    ids, unique = compressed(frame, cfg)
    features = []
    for (text, key, raw), request in zip(unique, requests, strict=True):
        codes = frozenset(_split_codes(raw, cfg.label_separator))
        if (text, key, codes) != (request["text"], request["key"], frozenset(request["ordinary"])):
            raise ValueError("Unpaired ordinary predictions.")
        features.append(hierarchy_features(request, codes))
    return requests, ids, np.asarray(features)[ids]


def hierarchy_scores(
    cfg: Config, digest: str, data: dict, identity: dict, val: pd.DataFrame, hold: pd.DataFrame,
    x: np.ndarray, xt: np.ndarray, weights: np.ndarray, *, predictions: dict | None = None,
) -> dict[str, np.ndarray]:
    """Refit both rankings on city-excluded validation rows. Keep ordinary decisions fixed."""
    if data["identity"] != identity:
        raise ValueError("Wrong hierarchy archive.")
    vr, vi, hv = aligned(val, cfg, data["validation"], digest, identity)
    tr, ti, ht = aligned(hold, cfg, data["holdout"], digest, identity)
    labels = [frozenset(_split_codes(s, cfg.label_separator)) for s in val.label]
    chosen, b2 = crossfit(
        vr, vi, labels, weights, fold_ids(linked_groups(val, by_cod=True)), expand=False, external=tr,
    )
    c1d = direct(np.c_[x, hv], exact_set_targets(val, cfg), weights, np.c_[xt, ht])
    if predictions is not None:
        for name, unique in (
            ("greedy", [frozenset(r["greedy"]) for r in tr]),
            ("A3", [frozenset(r["pool"][0]) for r in tr]),
            ("B2", chosen),
        ):
            predictions[name] = [unique[i] for i in ti]
    return {"B2": b2[ti], "C1d": c1d}
