"""Run A1–A3 only on the frozen Frontier grouped-COD validation partition."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from codllm.config import Config
from codllm.evaluation.artifacts import load_manifest, training_recipe, write_json, write_parquet
from codllm.evaluation.bootstrap import align_predictions
from codllm.evaluation.campaign_analysis import file_sha256, read_selected
from codllm.evaluation.cli import checkpoint_digest, load_reference
from codllm.evaluation.provenance import content_digest, evaluation_records
from codllm.evaluation.reference import EvaluationReference, cod_hash
from codllm.evaluation.scoring import score_publication
from codllm.models.icd_decoder import configure_decoder
from experiments.frontier_search import WIDTH, CodeSet, SearchResult, search

EQUAL = "frontier-decoder-trial/equal/run-30775423_1"
ORDINARY = "publication-v1/interaction-patience20/floor-0_synthetic-0.3_pretrain-48/run-0001"
SELECTIONS = {
    "ordinary": ("selected/val", 808832, "8e866b97fafae396402e21c5e69710b932bdf957841b2f3cd57abc9c8e084e18"),
    "greedy": ("val", 745216, "1ba8f44bd0e79e64ff7316885ad2c3a3cf8a8b18536551169fa870c382007830"),
}


def frozen_inputs(root: Path) -> tuple[Config, pd.DataFrame, EvaluationReference, dict, dict]:
    """Verify both selected exports against the original manifest and frozen decoder contract."""
    pub = root / EQUAL / "publication"
    if file_sha256(pub / "contract.json") != "9c26a2c03c63a6ff9247994a9298afd39d269d2d81036eeabdd4e389f5119bc1":
        raise ValueError("Unexpected equal-weight contract.")
    contract = json.loads((pub / "contract.json").read_text())
    frozen = json.loads((pub / "effective_config.json").read_text())
    if content_digest(training_recipe(frozen)) != contract["training_recipe_digest"]:
        raise ValueError("Training recipe mismatch.")
    ref = load_reference(pub)
    if ref.fingerprint != contract["reference_fingerprint"] or content_digest(
        dict(ref.payload(), fingerprint="")
    ) != ref.fingerprint:
        raise ValueError("Reference inventory mismatch.")
    cfg = Config(device=torch.device("cuda"), uncertainty_eval=False, final_test_eval_enabled=False)
    for field in (
        "dataset_text_column", "dataset_label_column", "training_input", "label_separator", "max_source_length",
        "max_target_length", "label_code_length", "max_label_count", "max_target_length_buffer", "torch_dtype",
        "icd10h_decoder_mode", "icd10h_depth_weights",
    ):
        setattr(cfg, field, frozen[field])
    if (cfg.icd10h_depth_weights, cfg.training_input, cfg.torch_dtype) != ([1] * 4, ["cod"], "auto"):
        raise ValueError("Expected the equal-weight COD-only hierarchy.")
    frame = load_manifest(pub, "val").sort_values("row_uid").reset_index(drop=True)
    truth = frame.assign(
        cod_hash=frame.cod_key.map(cod_hash),
        labels=frame[cfg.dataset_label_column].map(lambda x: [v.strip() for v in x.split(cfg.label_separator)]),
        predictions=[()] * len(frame),
    )
    truth = align_predictions(truth)
    baselines, evidence = {}, {"val_manifest": contract["manifests"]["val"]}
    for name, (scope, step, digest) in SELECTIONS.items():
        path = root / (EQUAL if name == "greedy" else ORDINARY) / "publication/predictions" / scope / "selected.json"
        saved, meta = read_selected(path)
        identity = meta["identity"]
        if meta["selected_sha256"] != digest or Path(identity["best_model_checkpoint"]).name != f"checkpoint-{step}":
            raise ValueError(f"Unexpected {name} selection.")
        saved = align_predictions(saved, truth)
        if not saved.language.equals(frame.language):
            raise ValueError("Language differs from frozen validation.")
        baselines[name] = saved.predictions.map(frozenset).tolist()
        evidence[name] = {"selected_sha256": digest, "step": step, "prediction_sha256": meta["prediction_sha256"]}
        if name == "greedy":
            if identity["reference_fingerprint"] != ref.fingerprint:
                raise ValueError("Selected hierarchy reference mismatch.")
            evidence["codec"] = identity["icd10h_decoder_fingerprint"]
    return cfg, frame, ref, baselines, evidence


def generate(
    root: Path, cfg: Config, texts: list[str], batch_size: int, evidence: dict
) -> list[SearchResult]:
    """Decode each distinct, byte-identical input once and retain the original record weighting later."""
    checkpoint = root / EQUAL / "finetune/checkpoint-745216"
    return generate_checkpoint(checkpoint, cfg, texts, batch_size, evidence)


def generate_checkpoint(
    checkpoint: Path, cfg: Config, texts: list[str], batch_size: int, evidence: dict, *, batch_mask: bool = False,
    parts: Path | None = None,
) -> list[SearchResult]:
    """Run unchanged A3 search on an explicitly selected hierarchy and verify the expected codec."""
    evidence.update(
        checkpoint_sha256=checkpoint_digest(checkpoint), torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(), batch_size=batch_size, width=WIDTH, length_penalty=0.0,
        budget=cfg.resolved_max_target_length(), unique_inputs=len(texts), precision="bf16 autocast",
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True, dtype="auto").to(cfg.device).eval()
    configure_decoder(cfg, model, tokenizer, allow_new_hierarchy=False, batch_mask=batch_mask)
    if model.icd10h_codec.fingerprint != evidence["codec"] or not torch.cuda.is_bf16_supported():
        raise ValueError("Expected the selected hierarchy and BF16-capable GPU.")
    results = []
    if parts is not None:
        identity = content_digest(dict(
            evidence=evidence, texts=texts, batch_mask=batch_mask, max_source=cfg.max_source_length,
            search=file_sha256(Path(__file__).with_name("frontier_search.py")),
        ))
        while (part := parts / f"{len(results)}.json").is_file():
            saved = json.loads(part.read_text())
            if saved["identity"] != identity or saved["offset"] != len(results) or (
                not saved["items"] or content_digest(saved["items"]) != saved["digest"]
            ):
                raise ValueError("Mismatched or damaged private search shard.")
            results.extend(SearchResult(
                tuple(r["greedy"]), list(map(tuple, r["beams"])),
                {tuple(k): v for k, v in r["scores"]}, list(map(tuple, r["expanded"])),
            ) for r in saved["items"])
        print(f"Restored {len(results)} verified inputs.", flush=True)
    persisted = len(results)
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
        for offset in range(len(results), len(texts), batch_size):
            inputs = tokenizer(
                texts[offset : offset + batch_size], padding=True, truncation=True, max_length=cfg.max_source_length,
                return_tensors="pt",
            ).to(cfg.device)
            results.extend(search(model, inputs, evidence["budget"]))
            if parts is not None and (len(results) - persisted >= 4096 or len(results) == len(texts)):
                items = [
                    dict(greedy=r.greedy, beams=r.beams, expanded=r.expanded, scores=list(r.scores.items()))
                    for r in results[persisted:]
                ]
                write_json(parts / f"{persisted}.json", dict(
                    identity=identity, offset=persisted, digest=content_digest(items), items=items,
                ))
                persisted = len(results)
            if offset % (batch_size * 10) == 0:
                print(f"Decoded {len(results)}/{len(texts)} inputs in {time.monotonic()-start:.1f}s", flush=True)
    evidence["search_seconds"] = round(time.monotonic() - start, 2)
    if len(results) != len(texts):
        raise ValueError("Generation lost inputs.")
    return results


def diagnostics(
    candidates: list[list[CodeSet]], labels: list[CodeSet], weights: np.ndarray, greedy: list[CodeSet]
) -> dict[str, Any]:
    """Separate set coverage from ranking and the effect of knowing only the reference count."""
    coverage, counts, count_choice, union = [], [], [], []
    for options, target, original in zip(candidates, labels, greedy, strict=True):
        same_count = [p for p in options if len(p) == len(target)]
        coverage.append(target in options)
        counts.append(bool(same_count))
        count_choice.append(bool(same_count) and same_count[0] == target)
        union.append(target in options or target == original)
    return {
        name: {"records": sum(mask), "description_rate": float(np.average(mask, weights=weights))}
        for name, mask in (
            ("exact_in_pool", coverage), ("correct_count_available", counts),
            ("top_with_gold_count", count_choice), ("exact_with_greedy_added", union),
        )
    }


def compare(
    frame: pd.DataFrame, cfg: Config, ref: EvaluationReference, baselines: dict,
    results: list[SearchResult], membership: np.ndarray, output: Path,
) -> dict:
    """Score paired row and description outcomes with the publication scorer, preserving raw paths privately."""
    rows = evaluation_records(frame, cfg)
    labels = [frozenset(x.strip() for x in text.split(cfg.label_separator)) for text in frame[cfg.dataset_label_column]]
    weights = (1 / frame.cod_key.map(frame.cod_key.value_counts())).to_numpy()
    pools = [r.candidates() for r in results]
    private = frame[["row_uid"]].assign(input_index=membership)
    predictions = dict(baselines)
    report = {}
    for name in pools[0]:
        options = [pools[i][name] for i in membership]
        predictions[name] = [p[0] for p in options]
        report[name] = diagnostics(options, labels, weights, baselines["greedy"])
    hits = {name: np.array([p == y for p, y in zip(pred, labels, strict=True)]) for name, pred in predictions.items()}
    for name, pred in predictions.items():
        private[name] = [sorted(p) for p in pred]
        metrics, _ = score_publication(pred, labels, rows, ref)
        paired = {}
        for other, alt in predictions.items():
            gains = hits[name] & ~hits[other]
            losses = hits[other] & ~hits[name]
            swings = pd.Series(gains.astype(int) - losses, index=frame.index).groupby(frame.cod_key).sum()
            paired[other] = {
                "changed": sum(a != b for a, b in zip(pred, alt, strict=True)),
                "gains": int(gains.sum()), "losses": int(losses.sum()),
                "largest_description_gain": int(swings.max()),
            }
        keep = (
            "accuracy", "description_count", "description_exact_match", "single_cod_accuracy", "multi_cod_accuracy",
            "source_mean_macro_f1_ref", "macro_f1_ref", "macro_f1", "micro_f1", "sample_f1", "chapter_block_accuracy",
            "invalid_prediction_count",
        )
        selected = {k: metrics[f"pub_v1_{k}"] for k in keep}
        for key in ("frequency_1_9_accuracy", "novel_code_combination_accuracy"):
            selected[key] = metrics.get(f"pub_v1_{key}")
        report.setdefault(name, {}).update(
            metrics=selected, paired=paired, exact=int(hits[name].sum()),
            too_few=sum(len(p) < len(y) for p, y in zip(pred, labels, strict=True)),
            too_many=sum(len(p) > len(y) for p, y in zip(pred, labels, strict=True)),
        )
        print(f"{name}: {hits[name].sum()} exact", flush=True)
    write_parquet(output / "predictions.parquet", private)
    return report


def main() -> None:
    """Create a fresh private evaluation directory. Only summary.json may leave authorized storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg, frame, ref, baselines, evidence = frozen_inputs(args.checkpoints)
    membership, texts = pd.factorize(frame[cfg.dataset_text_column], sort=False)
    if (membership < 0).any():
        raise ValueError("Missing validation input.")
    print(f"Verified {len(frame)} aligned validation records.", flush=True)
    results = generate(args.checkpoints, cfg, texts.tolist(), args.batch_size, evidence)
    write_json(args.output / "candidates.json", [
        {"greedy": r.greedy, "beams": r.beams, "expanded": r.expanded, "scores": list(r.scores.items())}
        for r in results
    ])
    report = compare(frame, cfg, ref, baselines, results, membership, args.output)
    write_json(args.output / "summary.json", {"evidence": evidence, "arms": report})


if __name__ == "__main__":
    main()
