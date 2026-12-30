"""Cross-fit Frontier candidate selection on the original grouped validation partition only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from codllm.config import Config
from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import file_sha256, read_selected
from codllm.evaluation.cli import checkpoint_digest
from codllm.evaluation.provenance import evaluation_records
from codllm.evaluation.scoring import score_publication
from codllm.evaluation.splitting import linked_groups
from codllm.models.icd_decoder import configure_decoder
from codllm.uncertainty.correctness_features import HistoryIndex, model_phrases
from experiments.frontier_search import SearchResult, score_paths
from experiments.publication_frontier_search import EQUAL, ORDINARY, frozen_inputs

EARLY = "frontier-decoder-trial/early-weighted/run-30760033_2"
EARLY_SELECTION = "53cb0a1747d579ad9db22fd1c0df86f3332811a4eee2444889efe5d0020783e8"
EQUAL_WEIGHTS = "8918e14b116b0baf7f9a193ab68b106eaa92271af1be4cbc5515c1670b5e90fa"
SEARCH = {
    "predictions.parquet": "a09060dcbedfcf9954fa26b8c91edf677ab138af7bf8c38a243f79d443909cd4",
    "candidates.json": "132895f2c2e41e4f2155de57ec9f52ca48f19b7d1ee39547161ccb398c246ec6",
}


def verified_search(directory: Path, frame: pd.DataFrame, baselines: dict) -> tuple[pd.DataFrame, list]:
    """Require the original search outputs with identical UID and selected baseline associations."""
    for name, digest in SEARCH.items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Changed frozen search artifact {name}")
    saved = pd.read_parquet(directory / "predictions.parquet")
    if not saved.row_uid.equals(frame.row_uid) or any(
        saved[name].map(frozenset).tolist() != pred for name, pred in baselines.items()
    ):
        raise ValueError("Frozen search identity mismatch.")
    return saved, json.loads((directory / "candidates.json").read_text())


def prepare(root: Path, search: Path, output: Path) -> None:
    """Build private, reference-free candidate requests from A3, ordinary and historical training only."""
    from experiments.frontier_rerank import proposals

    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg, frame, _, baselines, evidence = frozen_inputs(root)
    saved, paths = verified_search(search, frame, baselines)
    membership, _ = pd.factorize(frame[cfg.dataset_text_column], sort=False)
    if not np.array_equal(membership, saved.input_index) or membership.min() < 0:
        raise ValueError("Validation inputs disagree with the frozen search.")
    print("Validated search and selected predictions.", flush=True)
    pub = root / EQUAL / "publication"
    train = load_manifest(pub, "original_train")
    groups = linked_groups(pd.concat([train, frame], ignore_index=True), by_cod=True)
    if np.intersect1d(groups[:len(train)], groups[len(train):]).size:
        raise ValueError("Training history overlaps validation.")
    history = HistoryIndex.fit(train, cfg)
    evidence.update(search=SEARCH, train=json.loads((pub / "contract.json").read_text())["manifests"]["original_train"])
    del train
    print("Verified disjoint original training history.", flush=True)
    frequencies = Counter()
    for votes in history.distributions:
        frequencies.update(votes)
    keys = model_phrases(frame, cfg)
    neighborhoods = history._neighbors(list(keys.unique()))
    indices, identities = pd.factorize(pd.MultiIndex.from_arrays([membership, baselines["ordinary"]]), sort=False)
    positions = np.unique(indices, return_index=True)[1]
    requests = []
    for (number, ordinary), position in zip(identities, positions, strict=True):
        item = paths[number]
        result = SearchResult(
            tuple(item["greedy"]), list(map(tuple, item["beams"])),
            {tuple(k): v for k, v in item["scores"]}, list(map(tuple, item["expanded"])),
        )
        request = proposals(result, ordinary, neighborhoods[keys.iloc[position]], frequencies, history.label_counts)
        request["text"] = frame[cfg.dataset_text_column].iloc[position]
        requests.append(request)
    if any(frozenset(requests[i]["pool"][0]) != frozenset(a) for i, a in zip(indices, saved.a3, strict=True)):
        raise ValueError("Could not reproduce A3 rankings.")
    write_json(output / "requests.json", dict(requests=requests, indices=indices.tolist(), evidence=evidence))
    print(f"Prepared {len(requests)} unique requests for {len(indices)} validation rows.", flush=True)


@torch.inference_mode()
def rescore(root: Path, output: Path) -> None:
    """Teacher-force new legal hierarchy paths and score ordinary Frontier's proposed output."""
    if (output / "scored.json").exists():
        raise FileExistsError("Use a fresh destination.")
    cfg, _, _, _, evidence = frozen_inputs(root)
    data = json.loads((output / "requests.json").read_text())
    checkpoints = {"hierarchy": root / EQUAL / "finetune/checkpoint-745216",
                   "ordinary": root / ORDINARY / "finetune/checkpoint-808832"}
    score_request_paths(cfg, data, evidence["codec"], checkpoints)
    write_json(output / "scored.json", data)
    print("Completed both checkpoints.", flush=True)


@torch.inference_mode()
def score_request_paths(cfg: Config, data: dict, expected_codec: str, checkpoints: dict[str, Path]) -> None:
    """Score ordinary outputs and, for the original B3 experiment only, expanded hierarchy paths."""
    from experiments.frontier_rerank import orders

    requests = data["requests"]
    if not torch.cuda.is_bf16_supported() or data["evidence"]["codec"] != expected_codec:
        raise ValueError("Expected the frozen hierarchy and BF16.")
    for name, checkpoint in checkpoints.items():
        digest = checkpoint_digest(checkpoint)
        data["evidence"][name + "_weights"] = digest
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True, dtype="auto")
        model.to(cfg.device).eval()
        jobs = []
        if name == "hierarchy":
            configure_decoder(cfg, model, tokenizer, allow_new_hierarchy=False)
            codec = model.icd10h_codec
            if digest != EQUAL_WEIGHTS or codec.fingerprint != expected_codec:
                raise ValueError("Changed hierarchy weights or vocabulary.")
            legal = set(codec.codes)
            for i, request in enumerate(requests):
                for j, candidate in enumerate(request["pool"]):
                    if j >= request["base"] and legal.issuperset(candidate):
                        jobs.extend((i, j, path) for path in orders(candidate))
        else:
            for i, request in enumerate(requests):
                request["confidence"] = None
                if request["ordinary"]:
                    jobs.extend((i, 0, path) for path in orders(request["ordinary"]))
        print(f"Scoring {len(jobs)} {name} paths.", flush=True)
        for offset in range(0, len(jobs), 64):
            batch = jobs[offset:offset + 64]
            inputs = tokenizer(
                [requests[i]["text"] for i, _, _ in batch], padding=True, truncation=True,
                max_length=cfg.max_source_length, return_tensors="pt",
            ).to(cfg.device)
            paths = [path for _, _, path in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if name == "hierarchy":
                    values = score_paths(model, inputs, paths, cfg.resolved_max_target_length())
                else:
                    targets = tokenizer(
                        text_target=[cfg.label_separator.join(p) for p in paths], padding=True, return_tensors="pt",
                    ).to(cfg.device)
                    labels = targets.input_ids.masked_fill(targets.attention_mask == 0, -100)
                    decoder = model.prepare_decoder_input_ids_from_labels(labels=labels)
                    logits = model(**inputs, decoder_input_ids=decoder, use_cache=False).logits
                    losses = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
                    values = (-losses.sum(dim=1)).tolist()
            for (i, j, _), value in zip(batch, values, strict=True):
                request = requests[i]
                old = request[name][j] if name == "hierarchy" else request["confidence"]
                score = float(np.logaddexp(old, value)) if old is not None else value
                if not np.isfinite(score):
                    raise ValueError("Non-finite rescoring result.")
                if name == "hierarchy":
                    request[name][j] = score
                else:
                    request["confidence"] = score
        del model
    data["evidence"]["unsupported_proposals"] = sum(r["hierarchy"].count(None) for r in requests)


def breakdown(frame: pd.DataFrame, labels: list, hits: dict) -> dict:
    """Separate single-code targets, singleton descriptions and singleton target sets."""
    target = pd.Series(labels)
    once = frame.cod_key.map(frame.cod_key.value_counts()) == 1
    single = target.map(len) == 1
    slices = {
        "single": single, "multi": ~single, "once": once, "single_once": single & once,
        "unique_label": target.map(target.value_counts()) == 1,
    }
    summary = {}
    for name, mask in slices.items():
        counts = dict(records=int(mask.sum()), descriptions=int(frame.cod_key[mask].nunique()))
        for arm in ("a3", "b2", "b2_b3", "greedy", "ordinary"):
            gains = mask & hits[arm] & ~hits["a3"]
            losses = mask & ~hits[arm] & hits["a3"]
            counts[arm] = dict(
                exact=int((mask & hits[arm]).sum()), gains=int(gains.sum()), losses=int(losses.sum()),
                gain_keys=int(frame.cod_key[gains].nunique()), loss_keys=int(frame.cod_key[losses].nunique()),
            )
        summary[name] = counts
    return summary


def evaluate(root: Path, search: Path, output: Path) -> None:
    """Compare frozen controls and both interventions on the same linked validation groups."""
    from experiments.frontier_rerank import crossfit, fold_ids, hierarchy_choice

    if (output / "summary.json").exists():
        raise FileExistsError("Completed comparison.")
    cfg, frame, ref, preds, evidence = frozen_inputs(root)
    saved, _ = verified_search(search, frame, preds)
    data = json.loads((output / "scored.json").read_text())
    if data["evidence"]["ordinary_weights"] != "ead0467715d3df0b04ccff193a98c1d1115ed7f5bac3a6fab5dc3466164710fa":
        raise ValueError("Changed ordinary Frontier weights.")
    if data["evidence"]["search"] != SEARCH or evidence["val_manifest"] != data["evidence"]["val_manifest"]:
        raise ValueError("Mismatched scoring inputs.")
    requests, indices = data["requests"], np.asarray(data["indices"])
    if any(
        requests[i]["text"] != text or frozenset(requests[i]["ordinary"]) != p
        for i, text, p in zip(indices, frame[cfg.dataset_text_column], preds["ordinary"], strict=True)
    ):
        raise ValueError("Misaligned requests.")
    baseline, _ = read_selected(root / EQUAL / "publication/predictions/val/selected.json")
    early, meta = read_selected(root / EARLY / "publication/predictions/val/selected.json")
    if meta["selected_sha256"] != EARLY_SELECTION:
        raise ValueError("Changed early-weighted selection.")
    aligned = align_predictions(early, align_predictions(baseline))
    if not aligned.language.equals(frame.language):
        raise ValueError("Changed early-weighted languages.")
    data["evidence"]["early_selection"] = EARLY_SELECTION
    preds["early"] = aligned.predictions.map(frozenset).tolist()
    preds["a3"] = saved.a3.map(frozenset).tolist()
    labels = [frozenset(x.strip() for x in s.split(cfg.label_separator)) for s in frame[cfg.dataset_label_column]]
    weights = (1 / frame.cod_key.map(frame.cod_key.value_counts())).to_numpy()
    groups = linked_groups(frame, by_cod=True)
    folds = fold_ids(groups)
    data["evidence"].update(groups=len(np.unique(groups)), fold_rows=np.bincount(folds).tolist(), seed=777)
    choices = [hierarchy_choice(r) for r in requests]
    preds["b3"] = [choices[i] for i in indices]
    private = frame[["row_uid"]].assign(fold=folds)
    coverage = {}
    for expand, name in [(False, "b2"), (True, "b2_b3")]:
        pools = [list(map(frozenset, r["pool"] if expand else r["pool"][:r["base"]])) for r in requests]
        eligible = np.array([y in pools[i] for i, y in zip(indices, labels, strict=True)])
        coverage[name] = dict(records=int(eligible.sum()), descriptions=float(np.average(eligible, weights=weights)))
        preds[name], private[name + "_confidence"] = crossfit(requests, indices, labels, weights, folds, expand=expand)
        print(f"Cross-fitted {name}", flush=True)
    hits = {name: np.array([p == y for p, y in zip(pred, labels, strict=True)]) for name, pred in preds.items()}
    if int(hits["a3"].sum()) != 66690 or coverage["b2"]["records"] != 69474:
        raise ValueError("Changed A3 baseline.")
    rows = evaluation_records(frame, cfg)
    arms = {}
    for name, pred in preds.items():
        private[name] = [sorted(p) for p in pred]
        metrics, _ = score_publication(pred, labels, rows, ref)
        keep = (
            "accuracy", "description_exact_match", "single_cod_accuracy", "multi_cod_accuracy", "macro_f1",
            "source_mean_macro_f1_ref", "micro_f1", "frequency_1_9_accuracy", "novel_code_combination_accuracy",
        )
        paired = {}
        for other in ("greedy", "a3", "b2", "b3"):
            delta = hits[name].astype(int) - hits[other].astype(int)
            net = pd.Series(delta).groupby(frame.cod_key).sum()
            paired[other] = dict(
                gains=int((delta > 0).sum()), losses=int((delta < 0).sum()), largest_gain=int(net.max()),
                largest_loss=int(net.min()), changed=sum(a != b for a, b in zip(pred, preds[other], strict=True)),
            )
        arms[name] = dict(exact=int(hits[name].sum()), paired=paired, **{k: metrics["pub_v1_" + k] for k in keep})
        print(name, arms[name]["exact"], paired["a3"], flush=True)
    write_parquet(output / "validation.parquet", private)
    write_json(output / "slices.json", breakdown(frame, labels, hits))
    write_json(output / "summary.json", dict(arms=arms, coverage=coverage, evidence=data["evidence"]))


def main() -> None:
    """Run CPU preparation, GPU likelihood scoring and CPU evaluation separately on private storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "rescore", "evaluate"), required=True)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.checkpoints, args.search, args.output)
    elif args.stage == "rescore":
        rescore(args.checkpoints, args.output)
    else:
        evaluate(args.checkpoints, args.search, args.output)


if __name__ == "__main__":
    main()
