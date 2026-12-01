"""Regression checks that validation calibration reaches production uncertainty scores."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch

from codllm.config import Config
from codllm.uncertainty import end_of_training
from codllm.uncertainty.calibration import TemperatureFit
from codllm.uncertainty.signals import UncertaintySignals, compute_per_record_signals


class Inputs(dict):
    """Minimal CPU tokenizer batch supporting the production device transfer."""

    def to(self, device: str) -> "Inputs":
        """Keep the synthetic tensor fixture on CPU."""
        return self


class Tokenizer:
    """Supply fixed input tokens and decode a fixed generated label."""

    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text: str, **kwargs: object) -> Inputs:
        """Return one synthetic encoder input."""
        return Inputs(input_ids=torch.tensor([[2, 1]]))

    def decode(self, tokens: torch.Tensor, **kwargs: object) -> str:
        """Decode the generated label for the test."""
        return "A00.1"


def test_temperature_changes_scores_without_changing_decoding() -> None:
    """Scoring uses logits/T while greedy generation receives identical arguments."""
    calls = []
    logits = torch.tensor([[0.0, 1.0, 3.0]])

    def generate(**kwargs: object) -> SimpleNamespace:
        """Return deterministic tokens and their distributions."""
        calls.append(kwargs)
        return SimpleNamespace(
            sequences=torch.tensor([[0, 2, 1]]), scores=(logits, logits)
        )

    model = SimpleNamespace(
        config=SimpleNamespace(decoder_start_token_id=0), generate=generate
    )
    raw = compute_per_record_signals(
        model, Tokenizer(), "x", device="cpu", max_new_tokens=8
    )
    scaled = compute_per_record_signals(
        model, Tokenizer(), "x", device="cpu", max_new_tokens=8, temperature=2.0
    )
    expected = (logits[0] / 2).log_softmax(dim=-1)
    assert scaled.mean_logprob == pytest.approx(expected[2].item())
    assert scaled.mean_entropy == pytest.approx(
        -(expected.exp() * expected).sum().item()
    )
    assert scaled.mean_entropy > raw.mean_entropy
    assert raw.prediction == scaled.prediction == "A00.1"
    assert "temperature" not in calls[0] and "temperature" not in calls[1]
    assert calls[0].keys() == calls[1].keys()


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf")])
def test_invalid_temperature_fails_before_inference(temperature: float) -> None:
    """Invalid calibration must not silently produce invalid confidence scores."""
    with pytest.raises(ValueError, match="finite and positive"):
        compute_per_record_signals(
            None, None, "x", device="cpu", max_new_tokens=8, temperature=temperature
        )


def test_pipeline_passes_validation_fit_to_holdout_scorer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The fitted validation temperature reaches every held-out record score."""
    cfg = Config()
    validation = pd.DataFrame(
        {cfg.dataset_text_column: ["calibration"], cfg.dataset_label_column: ["A00"]}
    )
    holdout = pd.DataFrame(
        {cfg.dataset_text_column: ["held-out"], cfg.dataset_label_column: ["A00"]}
    )
    observed = []

    def fit(
        model: Any, tokenizer: Any, frame: pd.DataFrame, **kwargs: Any
    ) -> TemperatureFit:
        """Ensure calibration sees only the supplied validation table."""
        assert frame is validation
        return TemperatureFit(2.5, 1.2, 0.8, 3, 1, 2000)

    def score(
        model: Any, tokenizer: Any, texts: list[str], **kwargs: Any
    ) -> dict[float, list[UncertaintySignals]]:
        """Capture the calibrated scorer call without downloading a model."""
        (temperature,) = kwargs["temperatures"]
        observed.extend((text, temperature) for text in texts)
        return {
            temperature: [
                UncertaintySignals("A00", 1, -0.2, -0.2, -0.2, 0.3, 0.3)
                for text in texts
            ]
        }

    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(end_of_training, "fit_temperature_on_val", fit)
    monkeypatch.setattr(end_of_training, "compute_batch_signals", score)
    monkeypatch.setattr(end_of_training, "log_temperature_to_wandb", lambda fit: None)
    model = SimpleNamespace(generate=True, training=False)
    result = end_of_training.run_end_of_training_uncertainty(
        cfg, model, None, holdout, val_df=validation, run_dir=tmp_path, device="cpu"
    )
    assert observed == [("held-out", 2.5)]
    assert result["temperature_applied"] is True
