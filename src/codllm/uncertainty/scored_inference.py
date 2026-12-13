"""Use the same greedy emission and score definitions in inference and frozen experiments."""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
import transformers

from codllm.config import Config
from codllm.evaluation.campaign_analysis import file_sha256
from codllm.evaluation.cli import checkpoint_digest
from codllm.inference.generation import _resolve_model_device
from codllm.models.icd_decoder import configure_decoder
from codllm.uncertainty import require_legacy_decoder, signals
from codllm.uncertainty.signals import compute_batch_signals


def load_frozen_coder(cfg: Config) -> tuple[Any, Any]:
    """Load the checkpoint and its tokenizer from the same local directory on one device."""
    if cfg.model_task != "seq2seq" or cfg.load_in_8bit:
        raise ValueError(
            "Correctness estimation requires an unquantized frozen seq2seq checkpoint."
        )
    if not Path(cfg.hf_model).is_dir():
        raise ValueError("Provide the frozen local checkpoint directory as --hf-model.")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        cfg.hf_model, local_files_only=True
    )
    model = (
        transformers.AutoModelForSeq2SeqLM.from_pretrained(
            cfg.hf_model, local_files_only=True, dtype=cfg.torch_dtype
        )
        .to(cfg.device)
        .eval()
    )
    configure_decoder(cfg, model, tokenizer, allow_new_hierarchy=False)
    require_legacy_decoder(model)
    return model, tokenizer


def generation_identity(
    cfg: Config, model: Any, *, checkpoint_sha256: str | None = None
) -> dict[str, Any]:
    """Identify the frozen weights, tokenizer, input contract and numerical decoding policy."""
    if cfg.model_task != "seq2seq":
        raise ValueError("Correctness estimation requires a seq2seq checkpoint.")
    require_legacy_decoder(model)
    if checkpoint_sha256 is None:
        directory = Path(cfg.hf_model)
        if not directory.is_dir():
            raise ValueError(
                "Use the local frozen checkpoint directory as --hf-model for correctness estimation."
            )
        checkpoint_sha256 = checkpoint_digest(directory)
    return {
        "checkpoint_sha256": checkpoint_sha256,
        "scoring": "greedy-token-scores-v1",
        "score_implementation": file_sha256(Path(signals.__file__)),
        "dtype": str(next(model.parameters()).dtype),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "quantized": bool(getattr(model, "is_quantized", False)),
        "max_source_length": cfg.max_source_length,
        "max_new_tokens": cfg.resolved_max_target_length(),
        "batch_size": cfg.per_device_eval_batch_size,
        "label_separator": cfg.label_separator,
        "dataset_text_column": cfg.dataset_text_column,
        "training_input": list(cfg.training_input),
        "text_field_separator": cfg.text_field_separator,
        "cod_prefix": cfg.input_field_prefix("cod"),
    }


def score_frame(
    cfg: Config,
    model: Any,
    tokenizer: Any,
    frame: pd.DataFrame,
    *,
    temperature: float = 1.0,
    legacy_temperature: float | None = None,
) -> pd.DataFrame:
    """Score each distinct *exact* model input once and restore original rows, indices and weights."""
    require_legacy_decoder(model)
    text = frame[cfg.dataset_text_column].fillna("").astype(str)
    positions, distinct = pd.factorize(text, sort=False)
    temperatures = tuple(
        dict.fromkeys(
            t for t in (1.0, temperature, legacy_temperature) if t is not None
        )
    )
    records = []
    device = str(_resolve_model_device(model, cfg.device))
    for start in range(0, len(distinct), cfg.per_device_eval_batch_size):
        batch = distinct[start : start + cfg.per_device_eval_batch_size].tolist()
        scores = compute_batch_signals(
            model,
            tokenizer,
            batch,
            device=device,
            max_source_length=cfg.max_source_length,
            max_new_tokens=cfg.resolved_max_target_length(),
            temperatures=temperatures,
        )
        for i, raw in enumerate(scores[1.0]):
            row = raw.as_dict()
            row["scaled_mean_entropy"] = scores[temperature][i].mean_entropy
            if legacy_temperature is not None:
                row["legacy_mean_entropy"] = scores[legacy_temperature][i].mean_entropy
            records.append(row)
    if len(records) != len(distinct):
        raise ValueError("Greedy scoring lost an input.")
    return pd.DataFrame(records).iloc[positions].set_axis(frame.index)
