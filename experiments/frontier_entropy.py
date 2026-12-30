"""Entropy-only referral for three frozen Frontier coders with unchanged member 1 predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression

from codllm.evaluation.artifacts import load_manifest, write_json, write_parquet
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.inference.council_manifest import create_council
from codllm.uncertainty.correctness import _validate_donors
from codllm.uncertainty.correctness_features import exact_set_targets
from codllm.uncertainty.scored_inference import generation_identity, load_frozen_coder, score_frame
from experiments.publication_council import best_threshold, donor_mask, matrix, members, review


def average_entropy(probs: torch.Tensor, tokens: torch.Tensor, eos: int, pad: int) -> torch.Tensor:
    """Average token entropy up to the first stop using the standard empty-output sentinel."""
    mask = ((tokens != eos) & (tokens != pad)).cumprod(1).bool()
    entropy = -torch.special.xlogy(probs, probs).sum(-1)
    count = mask.sum(1)
    return (entropy.masked_fill(~mask, 0).sum(1) / count.clamp_min(1)).masked_fill(count == 0, 1e9)


@torch.inference_mode()
def pooled(models: list, tokenizer, cfg, texts: list[str]) -> tuple[list[str], list[float]]:
    """Mix next-token probabilities at the same greedy primary prefix before taking entropy."""
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=cfg.max_source_length,
        return_token_type_ids=False,
    ).to(cfg.device)
    sequences = models[0].generate(
        **inputs, do_sample=False, num_beams=1, max_new_tokens=cfg.resolved_max_target_length(),
    )
    tokens = sequences[:, 1:]
    total = None
    for model in models:
        logits = model(**inputs, decoder_input_ids=sequences[:, :-1], use_cache=False).logits
        probabilities = logits.float().softmax(-1)
        if total is None:
            total = probabilities
        else:
            total.add_(probabilities)
    entropy = average_entropy(total / len(models), tokens, tokenizer.eos_token_id, tokenizer.pad_token_id)
    return [s.strip() for s in tokenizer.batch_decode(tokens, skip_special_tokens=True)], entropy.tolist()


def score(root: Path, output: Path) -> None:
    """Score only the pinned shared calibration and test inputs. Do not combine code decisions."""
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    specs = members(root)
    manifest = create_council(output / "members.json", specs, specs[0].id)
    primary = manifest.members[0]
    cfg = primary.config()
    models = []
    tokenizers = []
    for member in manifest.members:
        model, tokenizer = load_frozen_coder(member.config())
        if generation_identity(member.config(), model) != member.generation:
            raise ValueError("Unexpected council generation settings.")
        if tokenizers and tokenizer.get_vocab() != tokenizers[0].get_vocab():
            raise ValueError("Cannot pool different token vocabularies.")
        models.append(model)
        tokenizers.append(tokenizer)
    print("Three frozen coders verified.", cfg.device, cfg.per_device_eval_batch_size, flush=True)
    evidence = {"checkpoints": [m.checkpoint_sha256 for m in manifest.members]}
    for split in ("calibration", "test"):
        frame = load_manifest(primary.training_contract.parent, split).reset_index(drop=True)
        signals = []
        for m, model, tokenizer in zip(manifest.members, models, tokenizers, strict=True):
            raw = score_frame(m.config(), model, tokenizer, frame[["text"]])
            if not signals:
                predictions = raw.prediction
            signals.append(raw.mean_entropy.to_numpy())
        indices, unique = pd.factorize(frame.text, sort=False)
        if (indices < 0).any():
            raise ValueError("Missing model input.")
        values = []
        texts = []
        size = cfg.per_device_eval_batch_size
        for offset in range(0, len(unique), size):
            emitted, scores = pooled(models, tokenizers[0], cfg, unique[offset:offset + size].tolist())
            values.extend(scores)
            texts.extend(emitted)
        if [texts[i] for i in indices] != predictions.tolist():
            raise ValueError("Primary generation changed during pooling.")
        scored = frame[["row_uid"]].assign(
            prediction=predictions, primary=signals[0], mean=np.mean(signals, axis=0), pooled=np.array(values)[indices],
        )
        path = output / f"{split}.parquet"
        write_parquet(path, scored)
        evidence[split] = file_sha256(path)
        print(split, len(frame), len(unique), flush=True)
    write_json(output / "evidence.json", evidence)


def performance(frame: pd.DataFrame, errors: np.ndarray, confidence: np.ndarray, threshold: float | None) -> dict:
    """Summarize binary referral decisions at matched budgets, including tie sensitivity."""
    n = len(frame)
    if not n or not np.isfinite(confidence).all():
        raise ValueError("Invalid referral inputs.")
    single = frame.label.map(lambda x: len({s.strip() for s in x.split(",")}) == 1).to_numpy()
    once = ~frame.cod_key.duplicated(keep=False).to_numpy()
    result = dict(
        records=n, errors=int(errors.sum()), descriptions=int(frame.cod_key.nunique()),
        description_accuracy=float(1 - pd.Series(errors).groupby(frame.cod_key).mean().mean()),
        accuracy=float(1 - errors.mean()), threshold=threshold,
        selected=matrix(confidence < threshold, errors) if threshold is not None else None,
        largest=int(frame.cod_key.value_counts().max()), largest_errors=int(frame.cod_key[errors].value_counts().max())
        if errors.any() else 0,
    )
    for pct in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50):
        routed, stats = review(confidence, errors, pct)
        info = stats | matrix(routed, errors)
        for key, mask in (("single", single), ("multi", ~single), ("once", once), ("single_once", single & once)):
            info[key] = dict(
                records=int(mask.sum()), errors=int((mask & errors).sum()), flagged=int((mask & routed).sum()),
                caught=int((mask & errors & routed).sum()),
            )
        result[str(pct)] = info
    return result


def entropy_report(root: Path, output: Path, paired: Path) -> None:
    """Compare entropy queues without changing primary coding or fitting on the shared test."""
    specs = members(root)
    pub = specs[0].training_contract.parent
    evidence = json.loads((output / "evidence.json").read_text())
    from codllm.config import Config

    cfg = Config(training_input=["cod"])
    frames = []
    for split in ("calibration", "test"):
        path = output / f"{split}.parquet"
        if evidence[split] != file_sha256(path):
            raise ValueError("Changed entropy scores.")
        frame = load_manifest(pub, split).reset_index(drop=True)
        scores = pd.read_parquet(path)
        if not scores.row_uid.equals(frame.row_uid):
            raise ValueError("Changed entropy alignment.")
        frames.append(frame.join(scores.drop(columns="row_uid")))
    donors, test = frames
    _validate_donors(donors, test, cfg)
    fit = donor_mask(donors)
    y = ~exact_set_targets(donors, cfg)
    errors = ~exact_set_targets(test, cfg)
    b2 = pd.read_parquet(paired / "b2.parquet")
    mask = test.row_uid.isin(b2.row_uid).to_numpy()
    common = test.loc[mask].reset_index(drop=True)
    if not common.row_uid.equals(b2.row_uid):
        raise ValueError("Mismatch in paired council and B2 inputs.")
    out = {"evidence": evidence, "test": {}, "paired": {}}
    for key in ("primary", "mean", "pooled"):
        # Calibration can collapse different raw scores. Preserve raw entropy order at fixed budgets.
        x = donors[key].to_numpy()
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x[fit], y[fit].astype(float))
        cutoff = best_threshold(1 - model.predict(x[~fit]), y[~fit])
        values = test[key].to_numpy()
        confidence = 1 - model.predict(values)
        result = performance(test, errors, -values, 0)
        result.update(
            threshold=cutoff, selected=matrix(confidence < cutoff, errors),
            brier=float(np.mean((confidence - (~errors).astype(float)) ** 2)),
        )
        out["test"][key] = result
        paired_result = performance(common, errors[mask], -values[mask], 0)
        paired_result.update(threshold=cutoff, selected=matrix(confidence[mask] < cutoff, errors[mask]))
        out["paired"][key] = paired_result
        print(key, int(errors.sum()), result["10"]["tp"], result["20"]["tp"], flush=True)
    cutoff = json.loads((paired / "cutoff.json").read_text())["threshold"]
    out["paired"]["b2"] = performance(
        common, set_errors(common, b2.b2), b2.confidence.to_numpy(), cutoff,
    )
    write_json(output / "summary.json", out)


def set_errors(frame: pd.DataFrame, codes: pd.Series) -> np.ndarray:
    """Compare unordered complete code sets."""
    return np.array([
        frozenset(x.strip() for x in label.split(",")) != frozenset(pred)
        for label, pred in zip(frame.label, codes, strict=True)
    ])


def decoder_report(root: Path, output: Path, ordinary: Path, paired: Path) -> None:
    """Evaluate the full frozen B2 test independently of the council intersection."""
    from experiments.frontier_council_comparison import ORDINARY_TEST, shared
    from codllm.uncertainty.end_of_training import _split_codes

    target = shared(root, full=True)
    b2 = pd.read_parquet(output / "b2.parquet")
    if not target.row_uid.equals(b2.row_uid) or file_sha256(ordinary) != ORDINARY_TEST:
        raise ValueError("Decoder test mismatch.")
    baseline = pd.read_parquet(ordinary).set_index("row_uid").loc[target.row_uid].reset_index()
    threshold = json.loads((output / "cutoff.json").read_text())["threshold"]
    errors = set_errors(target, b2.b2)
    a3 = set_errors(target, b2.a3)
    reference = set_errors(target, baseline.prediction.map(lambda s: _split_codes(s, ",")))
    if not np.array_equal(~reference, baseline.exact_match):
        raise ValueError("Ordinary outcomes changed.")
    result = performance(target, errors, b2.confidence.to_numpy(), threshold)
    result["vs_a3"] = dict(
        errors=int(a3.sum()), gains=int((~errors & a3).sum()), losses=int((errors & ~a3).sum()),
        description_accuracy=float(1 - pd.Series(a3).groupby(target.cod_key).mean().mean()),
    )
    if not baseline.row_uid.equals(target.row_uid):
        raise ValueError("Ordinary test misaligned.")
    ordinary_result = performance(target, reference, baseline.combined.to_numpy(), 0.5)
    entropy = -baseline.scaled_mean_entropy.to_numpy()
    b2_shared = pd.read_parquet(paired / "b2.parquet")
    subset = target.set_index("row_uid").loc[b2_shared.row_uid].reset_index()
    selected = baseline.set_index("row_uid").loc[b2_shared.row_uid].reset_index()
    summary = dict(
        b2=result, ordinary=ordinary_result,
        ordinary_entropy=performance(target, reference, entropy, None),
        b2_on_ordinary_errors=performance(target, reference, b2.confidence.to_numpy(), None),
        ordinary_on_b2_errors=performance(target, errors, baseline.combined.to_numpy(), None),
        paired_ordinary=performance(subset, ~selected.exact_match.to_numpy(), selected.combined.to_numpy(), 0.5),
        paired_entropy=performance(
            subset, ~selected.exact_match.to_numpy(), -selected.scaled_mean_entropy.to_numpy(), None,
        ),
        paired_b2_changes=int((b2.set_index("row_uid").loc[b2_shared.row_uid].b2.map(frozenset).to_numpy()
                               != b2_shared.b2.map(frozenset).to_numpy()).sum()),
    )
    print("B2", result["records"], result["errors"], result["10"]["tp"], result["20"]["tp"], flush=True)
    write_json(output / "summary.json", summary)


def main() -> None:
    """Run entropy inference and calculate aggregate referral reports on authorized storage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--ordinary", type=Path)
    parser.add_argument("--stage", choices=("score", "entropy", "decoder"), required=True)
    args = parser.parse_args()
    if args.stage == "score":
        score(args.checkpoints / "frontier-council", args.output)
    elif (args.output / "summary.json").exists():
        raise FileExistsError("Completed referral report.")
    elif args.stage == "entropy" and args.paired:
        entropy_report(args.checkpoints / "frontier-council", args.output, args.paired)
    elif args.stage == "decoder" and args.ordinary and args.paired:
        decoder_report(args.checkpoints, args.output, args.ordinary, args.paired)
    else:
        parser.error("Provide --paired for entropy or --ordinary for decoder.")


if __name__ == "__main__":
    main()
