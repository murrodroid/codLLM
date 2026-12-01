"""Compute calibrated per-token summaries from a single greedy seq2seq generation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass
class UncertaintySignals:
    """Per-record uncertainty bundle from one greedy generation."""

    prediction: str
    n_tokens: int
    sum_logprob: float
    mean_logprob: float
    min_logprob: float
    mean_entropy: float
    first_token_entropy: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the signals."""
        return asdict(self)


# Empty generations rank last on all five signals and serialize to finite JSON.
_EMPTY_LOGPROB_SENTINEL = -1e9
_EMPTY_ENTROPY_SENTINEL = 1e9


def _aggregate_signals(
    decoded: str, token_logprobs: list[float], token_entropies: list[float]
) -> UncertaintySignals:
    """Build one record's summaries from its usable generated tokens."""
    if not token_logprobs:
        return UncertaintySignals(
            prediction=decoded,
            n_tokens=0,
            sum_logprob=_EMPTY_LOGPROB_SENTINEL,
            mean_logprob=_EMPTY_LOGPROB_SENTINEL,
            min_logprob=_EMPTY_LOGPROB_SENTINEL,
            mean_entropy=_EMPTY_ENTROPY_SENTINEL,
            first_token_entropy=_EMPTY_ENTROPY_SENTINEL,
        )
    total = sum(token_logprobs)
    entropy = sum(token_entropies)
    if not math.isfinite(total) or not math.isfinite(entropy):
        raise ValueError("Non-finite uncertainty on a generated token.")
    return UncertaintySignals(
        decoded,
        len(token_logprobs),
        total,
        total / len(token_logprobs),
        min(token_logprobs),
        entropy / len(token_entropies),
        token_entropies[0],
    )


def compute_batch_signals(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: str,
    max_source_length: int | None,
    max_new_tokens: int,
    temperatures: Sequence[float] = (1.0,),
) -> dict[float, list[UncertaintySignals]]:
    """Generate a batch once and summarize its selected tokens at every requested temperature."""
    result: dict[float, list[UncertaintySignals]] = {float(t): [] for t in temperatures}
    if not result or any(not math.isfinite(t) or t <= 0 for t in result):
        raise ValueError("Uncertainty temperatures must be finite and positive.")
    if not texts:
        return result
    inputs = tokenizer(
        list(texts),
        return_tensors="pt",
        truncation=True,
        max_length=max_source_length,
        padding=True,
        return_token_type_ids=False,
    )
    was_training = getattr(model, "training", False)
    if was_training:
        model.eval()
    try:
        with torch.no_grad():
            output = model.generate(
                **{key: value.to(device) for key, value in inputs.items()},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                output_scores=True,
                return_dict_in_generate=True,
            )
    finally:
        if was_training:
            model.train()
    n_steps = len(output.scores)
    sequences = output.sequences
    if (
        sequences.ndim != 2
        or sequences.shape[0] != len(texts)
        or sequences.shape[1] < n_steps
    ):
        raise ValueError(
            "Generated sequences do not align with the batch and its scored time steps."
        )
    generated = sequences[:, sequences.shape[1] - n_steps :]
    decoded = [
        tokenizer.decode(row, skip_special_tokens=True).strip()
        for row in generated.cpu()
    ]
    stops = torch.zeros_like(generated, dtype=torch.bool)
    generation = getattr(model, "generation_config", None)
    eos = getattr(generation, "eos_token_id", None)
    eos = tokenizer.eos_token_id if eos is None else eos
    pad = getattr(generation, "pad_token_id", None)
    stop_ids = list(eos) if isinstance(eos, (list, tuple)) else [eos]
    stop_ids.append(tokenizer.pad_token_id if pad is None else pad)
    for token_id in stop_ids:
        if token_id is not None:
            stops |= generated.eq(token_id)
    counts = (~stops).cumprod(dim=1).sum(dim=1).tolist()
    for temperature, rows in result.items():
        steps = []
        for ids, logits in zip(generated.T, output.scores, strict=True):
            log_probs = torch.log_softmax(logits.float() / temperature, dim=-1)
            chosen = log_probs.gather(1, ids[:, None]).squeeze(1)
            entropy = -(
                log_probs.exp() * log_probs.masked_fill(log_probs.isneginf(), 0.0)
            ).sum(dim=1)
            steps.append(torch.stack([chosen, entropy], dim=1))
        paired = (
            torch.stack(steps, dim=-1).tolist() if steps else [([], []) for _ in texts]
        )
        for text, count, (log_probs, entropies) in zip(
            decoded, counts, paired, strict=True
        ):
            rows.append(_aggregate_signals(text, log_probs[:count], entropies[:count]))
    return result


def compute_per_record_signals(
    model: Any,
    tokenizer: Any,
    source_text: str,
    *,
    device: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    max_source_length: int | None = None,
) -> UncertaintySignals:
    """Score one record with the shared greedy batch implementation."""
    return compute_batch_signals(
        model,
        tokenizer,
        [source_text],
        device=device,
        max_source_length=max_source_length,
        max_new_tokens=max_new_tokens,
        temperatures=(temperature,),
    )[temperature][0]
