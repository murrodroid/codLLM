"""Verify that the experiment and the public inference path score the same emission."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from codllm.config import Config, config_from_env
from codllm.evaluation.artifacts import training_recipe
from codllm.inference import cli, pipeline
from codllm.uncertainty import scored_inference
from codllm.uncertainty.signals import UncertaintySignals


def test_identical_inputs_keep_their_rows_and_share_raw_and_scaled_generation(
    monkeypatch,
):
    """Multiple references for a repeated input receive the exact same generated scores."""
    calls = []

    def fake_batch(
        model,
        tokenizer,
        texts,
        *,
        device,
        max_source_length,
        max_new_tokens,
        temperatures,
    ):
        calls.append((list(texts), temperatures))
        return {
            t: [UncertaintySignals(text, 1, -1, -1, -1, t, t) for text in texts]
            for t in temperatures
        }

    monkeypatch.setattr(scored_inference, "compute_batch_signals", fake_batch)
    frame = pd.DataFrame(
        {"text": ["a", "b", "a"], "label": ["X", "Y", "Z"]}, index=[5, 2, 1]
    )
    model = SimpleNamespace(device=torch.device("cpu"))
    cfg = Config(per_device_eval_batch_size=2)
    result = scored_inference.score_frame(cfg, model, None, frame, temperature=1.5)
    assert calls == [(["a", "b"], (1.0, 1.5))]
    assert result.index.tolist() == [5, 2, 1]
    assert result["prediction"].tolist() == ["a", "b", "a"]
    assert result["mean_entropy"].tolist() == [1, 1, 1]
    assert result["scaled_mean_entropy"].tolist() == [1.5, 1.5, 1.5]
    assert "label" not in result


def test_correctness_is_optional_for_inference_and_outside_training_recipe(
    tmp_path, monkeypatch, capsys
):
    """Both tabular and stdout inference expose the probability from the same raw answer."""
    from codllm.uncertainty.correctness import CorrectnessEstimator

    monkeypatch.setenv("CODLLM_CORRECTNESS_MODEL_PATH", str(tmp_path / "estimator"))
    cfg = config_from_env()
    assert cfg.correctness_model_path == str(tmp_path / "estimator")
    assert training_recipe(
        {
            "lr": 1.0,
            "correctness_model_path": "private",
            "uncertainty_temperature_max_records": 12,
        }
    ) == {"lr": 1.0}
    path = tmp_path / "phrases.txt"
    path.write_text("example\n")
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(
        scored_inference, "load_frozen_coder", lambda cfg: (model, object())
    )
    monkeypatch.setattr(
        scored_inference,
        "generation_identity",
        lambda *args, **kwargs: {"checkpoint_sha256": "test"},
    )
    monkeypatch.setattr(
        scored_inference,
        "score_frame",
        lambda *args, **kwargs: pd.DataFrame({"prediction": ["A00.000"]}),
    )
    detector = SimpleNamespace(predict=lambda frame: pd.DataFrame({"combined": [0.75]}))
    monkeypatch.setattr(
        CorrectnessEstimator, "load", lambda path, expected_identity: detector
    )
    output = pipeline.run_inference(cfg, pipeline.InferenceRequest(input_path=path))
    assert output["prediction_raw_text"].tolist() == ["A00.000"]
    assert output["p_exact_correct"].tolist() == [0.75]
    cli._emit_stdout_predictions(output)
    assert json.loads(capsys.readouterr().out)["p_exact_correct"] == 0.75
    cfg.model_task = "sequence_classification"
    with pytest.raises(ValueError, match="seq2seq"):
        pipeline.run_inference(cfg, pipeline.InferenceRequest(input_path=path))


def test_generation_identity_binds_emission_contract(tmp_path: Path):
    """Changing output length, separators or checkpoint bytes invalidates an estimator."""
    (tmp_path / "model.safetensors").write_bytes(b"synthetic-checkpoint")
    cfg = Config(hf_model=str(tmp_path))
    model = torch.nn.Linear(1, 1)
    first = scored_inference.generation_identity(cfg, model)
    cfg.label_separator = " | "
    assert scored_inference.generation_identity(cfg, model) != first
    cfg.label_separator = ","
    (tmp_path / "model.safetensors").write_bytes(b"different")
    assert scored_inference.generation_identity(cfg, model) != first


def test_training_retrieval_excludes_same_processed_spelling():
    """A transcription difference removed by cleaning cannot supply a historical vote for itself."""
    from codllm.uncertainty.correctness_features import HistoryIndex

    cfg = Config()
    history = pd.DataFrame(
        {
            "text": ["chronic bronchitis"],
            "cod_key": ["chronic.bronchitis"],
            "label": ["J40.000"],
        }
    )
    index = HistoryIndex.fit(history, cfg)
    evidence = index.features(history["text"], history["label"])
    assert evidence["neighbor_count"].tolist() == [0]
    assert evidence["predicted_set_support"].tolist() == [0]


def test_opt_in_inference_loads_a_real_frozen_safetensors_checkpoint(tmp_path):
    """Production inference opens a local tokenizer, frozen weights and private fitted estimator together."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        PreTrainedTokenizerFast,
        T5Config,
        T5ForConditionalGeneration,
    )

    from codllm.uncertainty.correctness import CorrectnessEstimator
    from codllm.uncertainty.rc_curve import UNCERTAINTY_SIGNAL_NAMES

    coder = tmp_path / "coder"
    native = Tokenizer(
        WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2, "text": 3}, unk_token="<unk>")
    )
    native.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=native, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=4,
            d_model=8,
            d_ff=16,
            num_heads=2,
            num_layers=1,
            num_decoder_layers=1,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    model.save_pretrained(coder)
    tok.save_pretrained(coder)
    cfg = Config(
        hf_model=str(coder),
        device=torch.device("cpu"),
        max_label_count=1,
        max_target_length=4,
        label_code_length=2,
        max_target_length_buffer=0,
        correctness_model_path=str(tmp_path / "estimator"),
    )
    original = pd.DataFrame(
        {
            "row_uid": ["train"],
            "text": ["old"],
            "cod_key": ["old"],
            "source_id": ["s"],
            "record_id": ["train"],
            "label": ["A00.000"],
        }
    )
    rows = []
    for i in range(90):
        phrase = f"observed phrase {i}"
        rows.append(
            {
                "row_uid": str(i),
                "record_id": str(i),
                "source_id": "s",
                "text": phrase,
                "cod_key": phrase,
                "label": "A00.000" if i % 2 else "B00.000",
                "prediction": "A00.000",
                "n_tokens": 1,
                **dict.fromkeys(UNCERTAINTY_SIGNAL_NAMES, float(i % 3)),
            }
        )
    detector = CorrectnessEstimator.fit(
        original,
        pd.DataFrame(rows),
        cfg,
        scored_inference.generation_identity(cfg, model),
    )
    detector.save(Path(cfg.correctness_model_path))
    infile = tmp_path / "input.txt"
    infile.write_text("text\ntext\n")
    outputs = pipeline.run_inference(cfg, pipeline.InferenceRequest(input_path=infile))
    assert outputs["p_exact_correct"].between(0, 1).all()
    assert (
        outputs["p_exact_correct"].nunique()
        == outputs["prediction_raw_text"].nunique()
        == 1
    )


def test_frozen_feature_join_rejects_reordered_and_changed_scores(tmp_path):
    """A valid table of features must still belong to these exact frozen records."""
    from codllm.evaluation.campaign_analysis import file_sha256
    from experiments.publication_correctness import attach_scores

    path = tmp_path / "scored.parquet"
    records = pd.DataFrame({"row_uid": ["b", "a"], "label": ["X", "Y"]})
    pd.DataFrame({"row_uid": ["b", "a"], "prediction": ["Y", "X"]}).to_parquet(
        path, index=False
    )
    digest = file_sha256(path)
    assert attach_scores(records, path, digest)["prediction"].tolist() == ["Y", "X"]
    with pytest.raises(ValueError, match="order"):
        attach_scores(records.iloc[::-1], path, digest)
    with pytest.raises(ValueError, match="Changed score"):
        attach_scores(records, path, "different")
