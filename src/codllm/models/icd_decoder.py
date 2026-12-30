"""Install and restore ICD10h decoding on Hugging Face seq2seq models."""

from __future__ import annotations

import hashlib
import inspect
import json
from functools import wraps
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer
from transformers.utils.hub import cached_file

from codllm.config import Config
from codllm.data import DataHandler
from codllm.labels.hierarchy import CODEC_VERSION, LEVEL_LENGTHS, build_codec


def _digest(value: Any) -> str:
    """Fingerprint a JSON value independently of dictionary order."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _embedding_sizes(model: Any) -> list[int]:
    """Return both vocabulary dimensions, including any padding capacity."""
    return [layer.weight.shape[0] for layer in (model.get_input_embeddings(), model.get_output_embeddings())]


def _contract(codec: Any, model: Any, tokenizer: Any) -> dict[str, Any]:
    """Describe the exact model and target vocabulary needed to interpret weights."""
    return {
        "version": CODEC_VERSION,
        "mode": codec.mode,
        **({"text_grammar_version": 2} if codec.mode == "legal_text" else {}),
        "level_lengths": list(LEVEL_LENGTHS),
        "codes": list(codec.codes),
        "masterlist_sha256": _digest(codec.codes),
        "weights": list(codec.weights),
        "separator": codec.separator,
        "node_ids": dict(codec.node_ids),
        "sep_id": codec.sep_id,
        "eos_id": tokenizer.eos_token_id,
        "pad_id": tokenizer.pad_token_id,
        "embedding_sizes": _embedding_sizes(model),
        "vocab_sha256": _digest(tokenizer.get_vocab()),
    }


@torch.no_grad()
def _initialize_rows(model: Any, tokenizer: Any, codec: Any, old_vocab: dict[str, int]) -> None:
    """Seed each new token from text-piece means, preserving both original T5 weight matrices."""
    entries = [*codec.node_ids.items(), (codec.separator, codec.sep_id)]
    new_ids = [index for _, index in entries]
    if set(new_ids).intersection(old_vocab.values()):
        raise ValueError("ICD10h node or separator token already exists in the base tokenizer.")
    pieces = tokenizer([text for text, _ in entries], add_special_tokens=False)["input_ids"]
    original = set(old_vocab.values())
    if any(not ids or not original.issuperset(ids) for ids in pieces):
        raise ValueError("ICD10h node initialization requires existing text-piece IDs.")
    size = max(len(tokenizer), *_embedding_sizes(model))
    if _embedding_sizes(model) != [size, size]:
        model.resize_token_embeddings(size, mean_resizing=False)
    seen = set()
    for layer in (model.get_input_embeddings(), model.get_output_embeddings()):
        weight = layer.weight
        if weight.data_ptr() in seen:
            continue
        seen.add(weight.data_ptr())
        for begin in range(0, len(entries), 256):
            group = pieces[begin : begin + 256]
            offsets = [0]
            for ids in group:
                offsets.append(offsets[-1] + len(ids))
            indices = torch.tensor([i for ids in group for i in ids], device=weight.device)
            means = torch.nn.functional.embedding_bag(
                indices,
                weight,
                torch.tensor(offsets, device=weight.device),
                include_last_offset=True,
                mode="mean",
            )
            weight[new_ids[begin : begin + len(group)]] = means


def _install_loss(model: Any, codec: Any) -> None:
    """Use one teacher-forced loss for direct forward, Trainer training and Trainer prediction."""
    forward = model.forward
    signature = inspect.signature(forward)

    @wraps(forward)
    def forward_with_loss(*args: Any, **kwargs: Any) -> Any:
        """Skip full-vocabulary CE and train on the legal decisions."""
        bound = signature.bind(*args, **kwargs)
        labels = bound.arguments.pop("labels", None)
        if labels is None:
            return forward(*args, **kwargs)
        if bound.arguments.get("decoder_input_ids") is None and bound.arguments.get("decoder_inputs_embeds") is None:
            bound.arguments["decoder_input_ids"] = model.prepare_decoder_input_ids_from_labels(labels=labels)
        output = forward(*bound.args, **bound.kwargs)
        if isinstance(output, tuple):
            return (codec.loss(output[0], labels), *output)
        return type(output)(loss=codec.loss(output.logits, labels), **output)

    model.forward = forward_with_loss
    model.accepts_loss_kwargs = False


def _install_generation(model: Any, tokenizer: Any, codec: Any, *, batch_mask: bool = False) -> None:
    """Apply constraints after HF resolves the per-call maximum length."""
    original = model._get_logits_processor

    @wraps(original)
    def processors(generation_config: Any, *args: Any, **kwargs: Any) -> Any:
        """Append a grammar mask shared by greedy and beam generation."""
        if generation_config.output_scores:
            raise ValueError("Uncertainty scoring is unsupported for constrained ICD10h decoding.")
        eos = generation_config.eos_token_id
        if eos != tokenizer.eos_token_id and eos != [tokenizer.eos_token_id]:
            raise ValueError("Generation EOS conflicts with the ICD10h tokenizer.")
        if generation_config.pad_token_id != tokenizer.pad_token_id:
            raise ValueError("Generation padding conflicts with the ICD10h tokenizer.")
        limit = generation_config.max_length
        codec.allowed([], limit - 1)

        def mask(input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            """Restrict each hypothesis independently and normalize hierarchical sibling scores."""
            masked = torch.full_like(scores, -torch.inf)
            remaining = limit - input_ids.shape[1]
            grouped: dict[int, list[tuple[int, list[int]]]] = {}
            for row, tokens in enumerate(input_ids.tolist()):
                prefix = tokens[1:]
                try:
                    allowed = codec.allowed(prefix, remaining)
                except ValueError:
                    # HF retains impossible filler beams when a node has fewer children than the beam width.
                    if generation_config.num_beams == 1:
                        raise
                    continue
                if allowed:
                    if batch_mask and codec.mode == "hierarchy":
                        grouped.setdefault(len(allowed), []).append((row, allowed))
                        continue
                    values = scores[row, allowed]
                    if codec.mode == "hierarchy":
                        values = values.log_softmax(dim=0).nan_to_num(nan=-torch.inf, neginf=-torch.inf)
                    masked[row, allowed] = values
            # Preserve the exact sibling set and its order, including for single-child nodes.
            for entries in grouped.values():
                rows, choices = zip(*entries, strict=True)
                indices = torch.tensor(rows, device=scores.device)[:, None]
                columns = torch.tensor(choices, device=scores.device)
                values = scores[indices, columns].log_softmax(dim=1)
                masked[indices, columns] = values.nan_to_num(nan=-torch.inf, neginf=-torch.inf)
            live = torch.isfinite(masked).any(dim=1).reshape(-1, generation_config.num_beams)
            if not live.any(dim=1).all():
                raise ValueError("Generation settings eliminated every legal ICD10h action.")
            return masked

        kwargs["logits_processor"] = [*(kwargs.get("logits_processor") or []), mask]
        return original(generation_config, *args, **kwargs)

    model._get_logits_processor = processors


def _validate_saved_options(cfg: Config, saved: dict[str, Any]) -> None:
    """Reject explicit options that cannot interpret the persisted model."""
    if (
        not isinstance(saved, dict)
        or saved.get("version") != CODEC_VERSION
        or saved.get("mode") != "hierarchy"
        or not {"weights", "separator", "codes", "vocab_sha256"}.issubset(saved)
    ):
        raise ValueError("Unsupported or damaged ICD10h decoder checkpoint metadata.")
    if cfg.model_task != "seq2seq" or cfg.icd10h_decoder_mode not in (
        None,
        "hierarchy",
    ):
        raise ValueError("Configured task or decoder mode conflicts with the ICD10h checkpoint.")
    if cfg.label_separator not in (Config.label_separator, saved.get("separator")):
        raise ValueError("Configured label separator conflicts with the ICD10h checkpoint.")
    if cfg.icd10h_depth_weights is not None and list(cfg.icd10h_depth_weights) != saved["weights"]:
        raise ValueError("Configured depth weights conflict with the ICD10h checkpoint.")


def resolve_training_decoder(cfg: Config) -> None:
    """Resolve local or cached checkpoint defaults before freezing data and training contracts."""
    cfg.validate_icd10h_decoder()
    local = Path(cfg.hf_model)
    if local.is_dir():
        path = local / "config.json"
    else:
        cached = cached_file(
            cfg.hf_model,
            "config.json",
            local_files_only=True,
            _raise_exceptions_for_gated_repo=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        path = Path(cached) if cached else None
    saved = json.loads(path.read_text()).get("icd10h_decoder") if path and path.is_file() else None
    if saved is not None:
        _validate_saved_options(cfg, saved)
        cfg.icd10h_decoder_mode = "hierarchy"
        cfg.label_separator = saved["separator"]
        cfg.icd10h_depth_weights = list(saved["weights"])
    elif cfg.icd10h_decoder_mode == "hierarchy" and cfg.icd10h_depth_weights is None:
        cfg.icd10h_depth_weights = [1.0] * len(LEVEL_LENGTHS)


def configure_decoder(
    cfg: Config, model: Any, tokenizer: Any, *, allow_new_hierarchy: bool = True, batch_mask: bool = False,
) -> None:
    """Install requested constraints or restore the self-contained hierarchy from model configuration."""
    cfg.validate_icd10h_decoder()
    saved = getattr(getattr(model, "config", None), "icd10h_decoder", None)
    marker = getattr(tokenizer, "init_kwargs", {}).get("icd10h_decoder_sha256")
    mode = cfg.icd10h_decoder_mode
    if saved is not None:
        _validate_saved_options(cfg, saved)
        if marker != _digest(saved):
            raise ValueError("ICD10h tokenizer and checkpoint decoder fingerprints disagree.")
        mode = "hierarchy"
    elif marker is not None:
        raise ValueError("ICD10h tokenizer requires missing decoder metadata in the model checkpoint.")
    if mode in (None, "legacy"):
        return
    if cfg.model_task != "seq2seq" or not getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        raise ValueError("ICD10h decoders require a seq2seq model.")
    if model.config.decoder_start_token_id != tokenizer.pad_token_id:
        raise ValueError("ICD10h decoding requires a pad-token decoder start.")
    if mode == "hierarchy" and saved is None and not allow_new_hierarchy:
        raise ValueError("Inference requires a trained ICD10h hierarchy checkpoint.")
    if mode == "hierarchy" and saved is None and getattr(model, "is_quantized", False):
        raise ValueError("New hierarchy embeddings require an unquantized seq2seq model.")
    old_vocab = tokenizer.get_vocab()
    if max(old_vocab.values()) >= min(_embedding_sizes(model)):
        raise ValueError("Tokenizer vocabulary exceeds the model's input or output embedding dimension.")
    if saved is not None and _digest(old_vocab) != saved.get("vocab_sha256"):
        raise ValueError("ICD10h checkpoint tokenizer vocabulary fingerprint mismatch.")
    codes = saved["codes"] if saved is not None else DataHandler(cfg).get_masterlist_label_vocabulary()
    weights = saved["weights"] if saved is not None else cfg.icd10h_depth_weights
    separator = saved["separator"] if saved is not None else cfg.label_separator
    codec = build_codec(mode, codes, tokenizer, separator, weights)
    codec.masterlist_sha256 = _digest(codec.codes)
    if mode == "hierarchy":
        if saved is None:
            _initialize_rows(model, tokenizer, codec, old_vocab)
        contract = _contract(codec, model, tokenizer)
        if saved is not None and saved != contract:
            raise ValueError("ICD10h decoder metadata conflicts with the tokenizer, hierarchy or model dimensions.")
        model.config.icd10h_decoder = contract
        tokenizer.init_kwargs["icd10h_decoder_sha256"] = _digest(contract)
        cfg.icd10h_decoder_mode = codec.mode
        cfg.icd10h_depth_weights = list(codec.weights)
        cfg.label_separator = codec.separator
        _install_loss(model, codec)
    codec.fingerprint = _digest(_contract(codec, model, tokenizer))
    _install_generation(model, tokenizer, codec, batch_mask=batch_mask)
    tokenizer.icd10h_codec = model.icd10h_codec = codec


def verify_trainer_checkpoint(model: Any, checkpoint: str) -> None:
    """Check that Trainer can load a weight-only state dict into the live decoder."""
    current = getattr(getattr(model, "config", None), "icd10h_decoder", None)
    path = Path(checkpoint)
    config_path = path / "config.json"
    saved = json.loads(config_path.read_text()).get("icd10h_decoder") if config_path.is_file() else None
    if current != saved:
        raise ValueError(f"ICD10h hierarchy mismatch at Trainer checkpoint {checkpoint}.")
    if saved is not None:
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer.init_kwargs.get("icd10h_decoder_sha256") != _digest(saved) or (
            _digest(tokenizer.get_vocab()) != saved.get("vocab_sha256")
        ):
            raise ValueError(f"ICD10h tokenizer mismatch at Trainer checkpoint {checkpoint}.")
