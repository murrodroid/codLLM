import json
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from codllm.config import Config
from codllm.models.icd_decoder import configure_decoder

Loader = Callable[[Config], Tuple[PreTrainedModel, PreTrainedTokenizerBase]]

MODEL_REGISTRY: Dict[str, Loader] = {}


def _apply_hf_runtime_env(cfg: Config) -> None:
    """Set Hugging Face runtime flags required for stable model loading."""
    if cfg.disable_safetensors_conversion:
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"


def _resolve_hf_token(cfg: Config) -> Optional[str]:
    """Resolve Hugging Face token from config, then environment variables."""
    if cfg.hf_token:
        return cfg.hf_token

    return os.getenv("HUGGINGFACE_HUB_TOKEN") or os.getenv("HF_TOKEN")


def _resolve_torch_dtype(dtype_name: Optional[str]) -> Optional[object]:
    """Convert a config dtype string into a torch dtype accepted by transformers."""
    if dtype_name in (None, "auto"):
        return dtype_name

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported torch_dtype '{dtype_name}'.")
    return dtype_map[dtype_name]


def _build_model_kwargs(cfg: Config, token: Optional[str]) -> Dict[str, object]:
    """Build model loading kwargs with hardware-safe defaults."""
    dtype = _resolve_torch_dtype(cfg.torch_dtype)
    kwargs: Dict[str, object] = {
        "trust_remote_code": cfg.trust_remote_code,
        "use_safetensors": cfg.use_safetensors,
    }
    if dtype is not None:
        kwargs["dtype"] = dtype

    device_map = cfg.resolved_device_map()
    if device_map is not None:
        kwargs["device_map"] = device_map

    if token:
        kwargs["token"] = token

    if cfg.load_in_8bit and cfg.uses_cuda():
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    return kwargs


def load_default_seq2seq(
    cfg: Config,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load an AutoModelForSeq2SeqLM and tokenizer for any HF model id."""
    _apply_hf_runtime_env(cfg)
    token = _resolve_hf_token(cfg)
    model_kwargs = _build_model_kwargs(cfg, token)
    local = Path(cfg.hf_model)
    if (
        (local / "config.json").is_file()
        and ((local / "model.safetensors").is_file() or (local / "model.safetensors.index.json").is_file())
        and json.loads((local / "config.json").read_text()).get("icd10h_decoder") is not None
    ):
        model_kwargs["use_safetensors"] = True
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.hf_model, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.hf_model,
        use_fast=True,
        trust_remote_code=cfg.trust_remote_code,
        token=token,
    )
    return model, tokenizer


def load_default_sequence_classifier(
    cfg: Config,
    label2id: Optional[dict[str, int]] = None,
    id2label: Optional[dict[int, str]] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load an AutoModelForSequenceClassification and tokenizer."""
    _apply_hf_runtime_env(cfg)
    token = _resolve_hf_token(cfg)
    model_kwargs = _build_model_kwargs(cfg, token)
    if label2id is not None:
        model_kwargs["label2id"] = dict(label2id)
        model_kwargs["num_labels"] = len(label2id)
    if id2label is not None:
        model_kwargs["id2label"] = {int(key): value for key, value in id2label.items()}
        model_kwargs["num_labels"] = len(id2label)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.hf_model, **model_kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.hf_model,
        use_fast=True,
        trust_remote_code=cfg.trust_remote_code,
        token=token,
    )
    return model, tokenizer


def load_base_model(
    cfg: Config,
    label2id: Optional[dict[str, int]] = None,
    id2label: Optional[dict[int, str]] = None,
    *,
    allow_new_hierarchy: bool = True,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a model using task type and optional registry overrides."""
    cfg.validate_icd10h_decoder()
    if cfg.model_task == "sequence_classification":
        model, tokenizer = load_default_sequence_classifier(cfg, label2id, id2label)
    else:
        loader = MODEL_REGISTRY.get(cfg.hf_model, load_default_seq2seq)
        model, tokenizer = loader(cfg)
    configure_decoder(cfg, model, tokenizer, allow_new_hierarchy=allow_new_hierarchy)
    return model, tokenizer
