"""Offline checks for the combined ranking and permutation objective."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from transformers import Seq2SeqTrainingArguments

from codllm.config import Config, config_from_env
from codllm.data import DataHandler
from codllm.evaluation.artifacts import training_recipe
from codllm.experiments.specs import load_experiment_spec
from codllm.models.icd_decoder import configure_decoder
from codllm.training import beam_set
from test_icd10h_decoder_runtime import local_components

CODES = ["A00.000", "A00.001", "B01.000", "B02.000", "B03.000"]


def test_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the experimental difference and preserve legacy recipe digests."""
    run = load_experiment_spec("runs/publication/frontier_beam_set.toml").expanded_runs()[0]
    equal = load_experiment_spec("runs/publication/frontier_decoder_trial.toml").expanded_runs()[0]
    assert {k for k in run.env.keys() | equal.env.keys() if run.env.get(k) != equal.env.get(k)} == {
        "CODLLM_ICD10H_TRAINING_OBJECTIVE", "CODLLM_OUTPUT_DIR", "WANDB_NAME"
    }
    for k, v in run.env.items():
        monkeypatch.setenv(k, v)
    cfg = config_from_env()
    assert training_recipe(asdict(cfg))["icd10h_training_objective"] == "beam_set_v1"
    cfg.icd10h_depth_weights = [2, 1, 1, 1]
    with pytest.raises(ValueError, match="equal-weight"):
        cfg.validate_icd10h_decoder()
    cfg.icd10h_training_objective = "path"
    old = asdict(cfg)
    del old["icd10h_training_objective"]
    assert training_recipe(asdict(cfg)) == training_recipe(old)


def test_combined_loss(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Check exact marginalization, margin gradients, chunking and the Trainer mining schedule."""
    model, tokenizer = local_components()
    monkeypatch.setattr(DataHandler, "get_masterlist_label_vocabulary", lambda _: CODES)
    configure_decoder(Config(icd10h_decoder_mode="hierarchy"), model, tokenizer)
    codec = model.icd10h_codec
    model.train()
    inputs = dict(tokenizer(["A"], return_token_type_ids=False, return_tensors="pt"))
    orders = codec.encode_targets([",".join(CODES[:2]), ",".join(reversed(CODES[:2]))], 43)
    scores = []
    for order in orders:
        logits = model(**inputs, decoder_input_ids=torch.tensor([[0, *order[:-1]]])).logits[0]
        parts = []
        for pos, token in enumerate(order):
            legal = codec.allowed(order[:pos], 43 - pos)
            if len(legal) > 1:
                parts.append(logits[pos, legal].log_softmax(0)[legal.index(token)])
        scores.append(torch.stack(parts).sum())
    expected = -torch.stack(scores).logsumexp(0) / len(parts)
    args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, report_to="none", generation_max_length=44,
    )
    trainer = beam_set.BeamSetTrainer(model=model, args=args, processing_class=tokenizer, stage_name="finetune")
    monkeypatch.setattr(beam_set, "CHUNK", 1)
    monkeypatch.setattr(beam_set, "MARGIN", 100.0)
    batch = dict(inputs, labels=torch.tensor([orders[1]]))
    loss, stats = trainer.compute_loss(model, batch, return_outputs=True)
    torch.testing.assert_close(stats["set_nll"], expected)
    assert model.training and stats["beam_hinge"] > 0
    loss.backward()
    assert model.shared.weight.grad.isfinite().all() and model.shared.weight.grad.norm() > 0
    trainer.state.global_step = 1
    batch["labels"] = torch.tensor([orders[0]])
    torch.testing.assert_close(trainer.compute_loss(model, batch), expected)
    model.eval()
    torch.testing.assert_close(trainer.compute_loss(model, batch), model(**batch).loss)


def test_paired_validation(tmp_path: Path) -> None:
    """Compare verified exports and reject changed labels before reporting."""
    import json

    import pandas as pd

    from codllm.evaluation.artifacts import write_json, write_parquet
    from codllm.evaluation.provenance import content_digest
    from codllm.evaluation.validation_comparison import compare_validation

    def save(name: str, predictions: list[str], label: str = "A") -> Path:
        """Write one synthetic selected validation artifact."""
        run = tmp_path / name
        pub = run / "publication"
        directory = pub / "predictions/val"
        write_json(pub / "contract.json", {"manifests": {"val": {"rows": 1, "digest": "same"}}})
        records = [dict(row_uid="1", source_id="s", record_id="x", cod_hash="h", labels=[label],
                        language="en", predictions=predictions)]
        identity = {"scope": "val", "best_model_checkpoint": "checkpoint-1"}
        digest = content_digest({"identity": identity, "records": records})
        metrics = {f"pub_v1_{key}": 0.0 for key in (
            "accuracy", "macro_f1", "source_mean_macro_f1_ref", "micro_f1", "sample_f1",
            "single_cod_accuracy", "multi_cod_accuracy", "chapter_block_accuracy",
        )}
        metrics["pub_v1_accuracy"] = float(predictions == [label])
        write_parquet(directory / "rows.parquet", pd.DataFrame(records))
        write_json(directory / "selected.json", dict(
            identity=identity, predictions="rows.parquet", digest=digest, metrics=metrics,
        ))
        return run

    current = save("current", ["A"])
    with pytest.raises(ValueError, match="labels"):
        compare_validation(current, [save("bad", ["A"], "B")])
    compare_validation(current, [save("old", ["B"])])
    result = json.loads((current / "publication/validation_comparison.json").read_text())["comparisons"][0]
    assert (result["gains"], result["losses"], result["delta"]["description_exact_match"]) == (1, 0, 1)
