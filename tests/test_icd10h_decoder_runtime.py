"""CPU checks for installing, training, saving and restoring a local T5 hierarchy."""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Seq2SeqTrainingArguments,
    T5Config,
    T5ForConditionalGeneration,
)

from codllm.config import Config
from codllm.data import DataHandler
from codllm.models.icd_decoder import configure_decoder, verify_trainer_checkpoint
from codllm.trainer_logging import StageScopedSeq2SeqTrainer


def local_components(tied: bool = False) -> tuple:
    """Make an offline model with spare padded vocabulary rows and separately initialized head."""
    vocab = {token: i for i, token in enumerate(("<pad>", "</s>", "<unk>", "A", "A00", "B", "B01", ",", "x"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=12,
            d_model=8,
            d_ff=16,
            num_heads=2,
            d_kv=4,
            num_layers=1,
            decoder_start_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
            tie_word_embeddings=tied,
            dropout_rate=0,
        )
    )
    return model, tokenizer


@pytest.mark.parametrize("tied", [False, True])
def test_local_decoder_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tied: bool) -> None:
    """Preserve old IDs, initialize from text rows and restore exact logits without the masterlist."""
    model, tokenizer = local_components(tied)
    old_size = len(tokenizer)
    old_weights = [
        layer.weight.detach().clone() for layer in (model.get_input_embeddings(), model.get_output_embeddings())
    ]
    inputs = tokenizer("x", return_token_type_ids=False, return_tensors="pt")
    monkeypatch.setattr(
        DataHandler,
        "get_masterlist_label_vocabulary",
        lambda _: ["A00", "A00.0", "B01"],
    )
    cfg = Config(icd10h_decoder_mode="hierarchy", icd10h_depth_weights=[2, 1, 1, 1])
    configure_decoder(cfg, model, tokenizer)
    codec = tokenizer.icd10h_codec
    for old, layer in zip(
        old_weights,
        (model.get_input_embeddings(), model.get_output_embeddings()),
        strict=True,
    ):
        assert torch.equal(old[:old_size], layer.weight[:old_size])
        assert torch.equal(
            old[tokenizer.convert_tokens_to_ids("A00")],
            layer.weight[codec.node_ids["A00"]],
        )
    target = torch.tensor(codec.encode_targets(["A00,B01"], 12))
    model.eval()
    output = model(**inputs, labels=target)
    torch.testing.assert_close(output.loss, codec.loss(output.logits, target))
    output.loss.backward()
    for beams in (1, 4):
        ids = model.generate(**inputs, num_beams=beams, max_new_tokens=5)
        assert all(code in codec.codes for code in codec.decode_batch(ids)[0].split(","))
    with pytest.raises(ValueError, match="budget"):
        model.generate(**inputs, max_new_tokens=1)
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    def no_masterlist(_: DataHandler) -> list[str]:
        raise AssertionError("restoring a hierarchy should not read its source masterlist")

    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", no_masterlist)
    loaded = T5ForConditionalGeneration.from_pretrained(tmp_path)
    recovered = AutoTokenizer.from_pretrained(tmp_path)
    configure_decoder(Config(), loaded, recovered)
    assert recovered.icd10h_codec.fingerprint == codec.fingerprint
    torch.testing.assert_close(loaded(**inputs, labels=target).logits, output.logits)
    verify_trainer_checkpoint(loaded, str(tmp_path))
    with pytest.raises(ValueError, match="conflicts"):
        configure_decoder(Config(icd10h_decoder_mode="legacy"), loaded, recovered)
    recovered.add_tokens(["<unexpected>"])
    with pytest.raises(ValueError, match="fingerprint|dimension"):
        configure_decoder(Config(), loaded, recovered)


def test_resume_hierarchy_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise Trainer checkpoint creation, reload, another optimizer step and a conflicting resume."""
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: ["A00", "B01"])

    def trainer(max_steps: int) -> StageScopedSeq2SeqTrainer:
        model, tokenizer = local_components()
        configure_decoder(Config(icd10h_decoder_mode="hierarchy"), model, tokenizer)
        labels = tokenizer.icd10h_codec.encode_targets(["A00"], 8)[0]
        return StageScopedSeq2SeqTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=[{"input_ids": [8], "labels": labels}],
            args=Seq2SeqTrainingArguments(
                output_dir=str(tmp_path),
                use_cpu=True,
                max_steps=max_steps,
                save_steps=1,
                logging_steps=1,
                per_device_train_batch_size=1,
                report_to="none",
                disable_tqdm=True,
            ),
        )

    trainer(1).train()
    checkpoint = tmp_path / "checkpoint-1"
    resumed = trainer(2)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 2
    path = checkpoint / "config.json"
    changed = json.loads(path.read_text())
    changed["icd10h_decoder"]["weights"][0] = 3
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="hierarchy mismatch"):
        resumed.train(resume_from_checkpoint=str(checkpoint))


def test_legacy_checkpoint_keeps_exact_behavior(tmp_path: Path) -> None:
    """An old checkpoint has identical model outputs, generation and vocabulary with either legacy setting."""
    from codllm.models import load_base_model

    base, tokenizer = local_components()
    base.eval()
    base.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    inputs = tokenizer("x", return_token_type_ids=False, return_tensors="pt")
    labels = torch.tensor([[3, 1]])
    for mode in (None, "legacy"):
        cfg = Config(
            hf_model=str(tmp_path),
            use_safetensors=True,
            torch_dtype="float32",
            load_in_8bit=False,
            icd10h_decoder_mode=mode,
        )
        model, recovered = load_base_model(cfg)
        assert not hasattr(model, "icd10h_codec")
        assert recovered.get_vocab() == tokenizer.get_vocab()
        assert torch.equal(model(**inputs, labels=labels).logits, base(**inputs, labels=labels).logits)
        assert torch.equal(
            model.generate(**inputs, max_new_tokens=3),
            base.generate(**inputs, max_new_tokens=3),
        )


def test_hierarchy_checkpoint_normal_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the production loader with implicit mode and its default safetensor policy."""
    from codllm.models import load_base_model
    from codllm.models.icd_decoder import resolve_training_decoder

    model, tokenizer = local_components()
    cfg = Config(icd10h_decoder_mode="hierarchy", label_separator=";")
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: ["A00", "B01"])
    configure_decoder(cfg, model, tokenizer)
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    inference_cfg = Config(hf_model=str(tmp_path), torch_dtype="float32", load_in_8bit=False)
    restored, _ = load_base_model(inference_cfg, allow_new_hierarchy=False)
    assert restored.icd10h_codec.fingerprint == model.icd10h_codec.fingerprint
    assert inference_cfg.label_separator == ";"
    training_cfg = Config(hf_model=str(tmp_path))
    resolve_training_decoder(training_cfg)
    assert training_cfg.icd10h_decoder_mode == "hierarchy"
    assert training_cfg.icd10h_depth_weights == [1, 1, 1, 1]
    assert training_cfg.label_separator == ";"


def test_legal_text_generation_preserves_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control constrains actual greedy/beam outputs from the original tokenizer and model."""
    model, tokenizer = local_components()
    model.eval()
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: ["A00", "B01"])
    old_vocab = tokenizer.get_vocab()
    inputs = tokenizer("x", return_token_type_ids=False, return_tensors="pt")
    labels = torch.tensor([[4, 1]])
    original = model(**inputs, labels=labels)
    configure_decoder(Config(icd10h_decoder_mode="legal_text"), model, tokenizer)
    torch.testing.assert_close(original.loss, model(**inputs, labels=labels).loss)
    assert old_vocab == tokenizer.get_vocab()
    for beams in (1, 4):
        ids = model.generate(**inputs, max_new_tokens=5, num_beams=beams)
        assert all(code in {"A00", "B01"} for code in tokenizer.icd10h_codec.decode_batch(ids)[0].split(","))
