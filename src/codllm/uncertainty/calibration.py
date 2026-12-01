"""Fit one positive temperature to validation-token NLL with bounded logit memory."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from codllm.config import Config
from codllm.evaluation.artifacts import write_json


@dataclass
class TemperatureFit:
    """Validation-token fit and its row-weighted calibration population."""

    temperature: float
    nll_before: float
    nll_after: float
    n_tokens: int
    n_records: int
    max_records: int | None = None
    eligible_records: int = 0
    n_unique_pairs: int = 0
    source_counts: dict[str, int] = field(default_factory=dict)
    sampling_seed: int | None = None
    objective_passes: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-ready fit statistics and sampling provenance."""
        return asdict(self)


def _eligible_rows(
    frame: pd.DataFrame,
    text: str,
    label: str,
    tokenizer: Any,
    batch_size: int,
    max_target_length: int,
) -> tuple[pd.DataFrame, dict[str, torch.Tensor]]:
    """Keep nonmissing pairs with usable target tokens and encode each distinct reference once."""
    columns = [text, label, *(c for c in ("source_id", "row_uid") if c in frame)]
    eligible = frame.loc[:, columns].dropna(subset=[text, label]).copy()
    for column in (text, label):
        eligible[column] = eligible[column].astype(str)
        eligible = eligible.loc[eligible[column].str.strip().ne("")]
    eligible["source_id"] = (
        eligible.get("source_id", pd.Series("", index=eligible.index))
        .astype("string")
        .fillna("")
    )
    labels = eligible[label].unique()
    targets = {}
    for start in range(0, len(labels), batch_size):
        names = labels[start : start + batch_size].tolist()
        encoded = tokenizer(
            text_target=names,
            truncation=True,
            max_length=max_target_length,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        ids = encoded["input_ids"]
        mask = encoded.get("attention_mask")
        if mask is None:
            pad = tokenizer.pad_token_id
            if pad is not None and pad == tokenizer.eos_token_id:
                raise ValueError(
                    "A target attention mask is required when the padding and EOS token IDs coincide."
                )
            mask = torch.ones_like(ids) if pad is None else ids.ne(pad)
        for name, row, active in zip(names, ids, mask.bool(), strict=True):
            tokens = row[active]
            if tokens.numel():
                targets[name] = tokens
    return eligible.loc[eligible[label].isin(targets)], targets


def _select_validation_rows(
    frame: pd.DataFrame, text: str, label: str, max_records: int | None, seed: int
) -> pd.DataFrame:
    """Allocate a capped sample proportionally across sources, covering each when feasible."""
    if max_records is None or max_records >= len(frame):
        return frame
    if max_records < 1:
        raise ValueError("The calibration record cap must be positive.")
    groups = frame.groupby("source_id", sort=True)
    sizes = groups.size()
    targets = max_records * sizes / len(frame)
    minimum = int(max_records >= len(sizes))
    quotas = np.floor(targets).astype(int).clip(lower=minimum)
    while quotas.sum() > max_records:
        source = (quotas - targets).where(quotas > minimum).idxmax()
        quotas[source] -= 1
    while quotas.sum() < max_records:
        source = (targets - quotas).where(quotas < sizes).idxmax()
        quotas[source] += 1
    rng = np.random.default_rng(seed)
    order = [text, label] + (["row_uid"] if "row_uid" in frame else [])
    return pd.concat(
        [
            part.sort_values(order).sample(n=int(quotas[source]), random_state=rng)
            for source, part in groups
        ]
    )


# Each batch carries logits and gold IDs for real target tokens, their multiplicities,
# and the numbers of original records and distinct input/target pairs represented.
LogitBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]


def _validation_batches(
    model: Any,
    tokenizer: Any,
    pairs: pd.Series,
    targets: dict[str, torch.Tensor],
    *,
    device: str,
    batch_size: int,
    max_source_length: int,
) -> Iterator[LogitBatch]:
    """Generate bounded teacher-forced batches over distinct exact input/target strings."""
    for start in range(0, len(pairs), batch_size):
        batch = pairs.iloc[start : start + batch_size]
        inputs = tokenizer(
            batch.index.get_level_values(0).tolist(),
            max_length=max_source_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        ids = torch.nn.utils.rnn.pad_sequence(
            [targets[name] for name in batch.index.get_level_values(1)],
            batch_first=True,
            padding_value=-100,
        )
        mask = ids.ne(-100)
        counts = torch.tensor(batch.to_numpy(), dtype=torch.long)
        weights = counts[:, None].expand_as(ids)[mask].to(device)
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(
                **{name: value.to(device) for name, value in inputs.items()},
                labels=ids,
            ).logits
        if logits.shape[:2] != ids.shape:
            raise ValueError(
                "Teacher-forced logits do not align with target token IDs."
            )
        yield logits[mask], ids[mask], weights, int(counts.sum()), len(batch)


def _fit_batches(
    batches: Callable[[], Iterator[LogitBatch]],
    *,
    max_iter: int = 100,
    initial_temperature: float = 1.0,
) -> TemperatureFit:
    """Minimize convex token NLL in inverse temperature by safeguarded scalar Newton steps."""
    if (
        not math.isfinite(initial_temperature)
        or initial_temperature <= 0
        or max_iter < 1
    ):
        raise ValueError(
            "Require a finite, positive initial temperature and at least one iteration."
        )
    beta = best_beta = 1.0
    minimum_beta = float(np.finfo(np.float32).eps)
    lower, upper = minimum_beta, math.inf
    best_nll = math.inf
    for step in range(max_iter):
        total_nll = total_gradient = total_curvature = 0.0
        n_tokens = n_records = n_pairs = 0
        for logits, target, weights, records, pairs in batches():
            with torch.no_grad():
                values = logits.float()
                values = values - values.gather(1, target[:, None])
                log_probs = torch.log_softmax(values * beta, dim=1)
                probs = log_probs.exp()
                mean = (probs * values).sum(dim=1)
                variance = (probs * (values - mean[:, None]).square()).sum(dim=1)
                loss = -log_probs.gather(1, target[:, None]).flatten()
                totals = torch.stack(
                    [
                        (loss * weights).sum(),
                        (mean * weights).sum(),
                        (variance * weights).sum(),
                    ]
                ).tolist()
            total_nll += totals[0]
            total_gradient += totals[1]
            total_curvature += totals[2]
            n_tokens += int(weights.sum())
            n_records += records
            n_pairs += pairs
        if not n_tokens:
            return TemperatureFit(
                initial_temperature, 0.0, 0.0, 0, 0, objective_passes=step + 1
            )
        nll, gradient, curvature = (
            x / n_tokens for x in (total_nll, total_gradient, total_curvature)
        )
        if not all(math.isfinite(x) for x in (nll, gradient, curvature)):
            raise ValueError("Non-finite validation logits or temperature objective.")
        if step == 0:
            before = nll
        if nll < best_nll:
            best_beta, best_nll = beta, nll
        if abs(gradient) < 1e-6 or (beta == lower and gradient > 0):
            break
        if gradient > 0:
            upper = beta
        else:
            lower = beta
        proposal = beta - gradient / curvature if curvature > 0 else math.inf
        if step == 0 and initial_temperature != 1.0:
            proposal = 1.0 / initial_temperature
        if proposal <= lower and lower == minimum_beta:
            proposal = lower
        elif not lower < proposal < upper:
            proposal = (lower + upper) / 2 if math.isfinite(upper) else 2 * beta
        if abs(proposal - beta) <= 1e-6 * beta:
            break
        beta = proposal
    return TemperatureFit(
        1.0 / best_beta,
        before,
        best_nll,
        n_tokens,
        n_records,
        n_unique_pairs=n_pairs,
        objective_passes=step + 1,
    )


def fit_temperature(
    logits: torch.Tensor,
    gold_ids: torch.Tensor,
    *,
    max_iter: int = 100,
    initial_temperature: float = 1.0,
) -> tuple[float, float, float]:
    """Fit a positive temperature on in-memory token logits and return before/after NLL."""
    if logits.ndim != 2 or gold_ids.ndim != 1 or len(gold_ids) != len(logits):
        raise ValueError(
            "Expected [tokens, vocabulary] logits and one gold ID per token."
        )
    batch = (
        logits.detach(),
        gold_ids,
        torch.ones_like(gold_ids),
        len(gold_ids),
        len(gold_ids),
    )
    fit = _fit_batches(
        lambda: iter([batch]),
        max_iter=max_iter,
        initial_temperature=initial_temperature,
    )
    return fit.temperature, fit.nll_before, fit.nll_after


def collect_val_logits(
    model: Any,
    tokenizer: Any,
    val_df: pd.DataFrame,
    *,
    device: str,
    max_source_length: int,
    max_target_length: int,
    text_column: str,
    label_column: str,
    max_records: int | None = None,
    seed: int = Config.seed,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Materialize token logits in original row order for diagnostics; production fitting streams them."""
    empty = (torch.empty(0), torch.empty(0, dtype=torch.long), 0)
    if val_df is None or val_df.empty:
        return empty
    eligible, targets = _eligible_rows(
        val_df,
        text_column,
        label_column,
        tokenizer,
        Config.per_device_eval_batch_size,
        max_target_length,
    )
    rows = _select_validation_rows(
        eligible,
        text_column,
        label_column,
        max_records,
        seed,
    )
    pairs = pd.Series(
        1, index=pd.MultiIndex.from_frame(rows[[text_column, label_column]]), dtype=int
    )
    values, labels, used = [], [], 0
    for logits, ids, _, count, _ in _validation_batches(
        model,
        tokenizer,
        pairs,
        targets,
        device=device,
        batch_size=Config.per_device_eval_batch_size,
        max_source_length=max_source_length,
    ):
        values.append(logits.detach().cpu())
        labels.append(ids.cpu())
        used += count
    return (torch.cat(values), torch.cat(labels), used) if used else empty


def fit_temperature_on_val(
    model: Any,
    tokenizer: Any,
    val_df: pd.DataFrame,
    *,
    device: str,
    max_source_length: int,
    max_target_length: int,
    text_column: str,
    label_column: str,
    max_records: int | None = None,
    batch_size: int = Config.per_device_eval_batch_size,
    seed: int = Config.seed,
) -> TemperatureFit | None:
    """Fit using every eligible validation record by default, streaming weighted batches per optimizer pass."""
    if batch_size < 1 or (max_records is not None and max_records < 1):
        raise ValueError(
            "Temperature batch size and any requested record cap must be positive."
        )
    if val_df is None or val_df.empty or not hasattr(model, "forward"):
        return None
    eligible, targets = _eligible_rows(
        val_df, text_column, label_column, tokenizer, batch_size, max_target_length
    )
    rows = _select_validation_rows(
        eligible, text_column, label_column, max_records, seed
    )
    pairs = rows.groupby([text_column, label_column], sort=True).size()

    def batches() -> Iterator[LogitBatch]:
        """Iterate the same weighted pairs on each exact objective evaluation."""
        return _validation_batches(
            model,
            tokenizer,
            pairs,
            targets,
            device=device,
            batch_size=batch_size,
            max_source_length=max_source_length,
        )

    was_training = getattr(model, "training", False)
    if was_training:
        model.eval()
    try:
        fit = _fit_batches(batches)
    finally:
        if was_training:
            model.train()
    if not fit.n_tokens:
        return None
    return replace(
        fit,
        max_records=max_records,
        eligible_records=len(eligible),
        source_counts=rows["source_id"].value_counts().to_dict(),
        sampling_seed=seed if len(rows) < len(eligible) else None,
    )


def write_temperature_json(fit: TemperatureFit, path: Path) -> Path:
    """Persist a temperature fit summary atomically."""
    write_json(path, fit.as_dict())
    return path


def log_temperature_to_wandb(
    fit: TemperatureFit, *, namespace: str = "uncertainty"
) -> None:
    """Log temperature and before/after NLL to the current W&B run."""
    try:
        import wandb
    except ImportError:
        return
    if getattr(wandb, "run", None) is not None:
        wandb.log(
            {
                f"{namespace}/temperature": fit.temperature,
                f"{namespace}/temperature_nll_before": fit.nll_before,
                f"{namespace}/temperature_nll_after": fit.nll_after,
                f"{namespace}/temperature_n_tokens": fit.n_tokens,
            }
        )
