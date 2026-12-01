"""Verify the validation population, weighted token fit and shared greedy scores."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch

from codllm.config import Config, config_from_env
from codllm.uncertainty import calibration, end_of_training, signals


class Tokenizer:
    """Encode small integer-token strings with EOS and ordinary right padding."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(
        self,
        texts: list[str] | None = None,
        *,
        text_target: list[str] | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Return padded model inputs with truncation."""
        values = text_target if text_target is not None else texts
        assert values is not None
        rows = [([int(t) for t in s.split()] + [1])[:max_length] for s in values]
        width = max(map(len, rows))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    def decode(self, tokens: torch.Tensor, **kwargs: Any) -> str:
        """Render the synthetic code tokens."""
        return " ".join(str(int(t)) for t in tokens if t > 1)


class Teacher(torch.nn.Module):
    """Return a known next-token distribution depending only on the source."""

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> SimpleNamespace:
        """Make gold padding observable to the test and produce batched logits."""
        assert self.training is False and labels.ne(0).all()
        logits = torch.zeros((*labels.shape, 4))
        return SimpleNamespace(
            logits=logits.scatter_(
                2, input_ids[:, :1, None].expand(-1, labels.shape[1], 1), 2.0
            )
        )


def test_full_fit_preserves_rows_and_matches_dense_token_loss() -> None:
    """A late source, duplicate targets and variable target lengths have natural token weight."""
    data = pd.DataFrame(
        {
            "text": ["2"] * 2001 + ["3", "2", None],
            "label": ["2"] * 2001 + ["2 3", "3", "2"],
            "source_id": ["a"] * 2001 + ["b", "b", "a"],
        }
    )
    model = Teacher().train()
    options = {
        "device": "cpu",
        "max_source_length": 5,
        "max_target_length": 5,
        "text_column": "text",
        "label_column": "label",
    }
    fit = calibration.fit_temperature_on_val(
        model, Tokenizer(), data, batch_size=2, seed=9, **options
    )
    assert model.training and fit.n_records == 2003 and fit.n_unique_pairs == 3
    assert fit.n_tokens == 4007 and fit.source_counts == {"a": 2001, "b": 2}
    sources = [2, 2] * 2001 + [3, 3, 3, 2, 2]
    target = torch.tensor([2, 1] * 2001 + [2, 3, 1, 3, 1])
    logits = torch.nn.functional.one_hot(torch.tensor(sources), 4).float() * 2
    before = torch.nn.functional.cross_entropy(logits, target).item()
    after = torch.nn.functional.cross_entropy(logits / fit.temperature, target).item()
    assert fit.nll_before == pytest.approx(before, abs=1e-5)
    assert fit.nll_after == pytest.approx(after, abs=1e-5)
    assert fit.nll_after < fit.nll_before


def test_capped_calibration_is_source_representative_and_repeatable() -> None:
    """An explicit cap draws from the complete eligible population independent of row ordering."""
    data = pd.DataFrame(
        {
            "text": list(map(str, range(100))),
            "label": "2",
            "source_id": ["a"] * 90 + ["b"] * 10,
        }
    )
    selected = calibration._select_validation_rows(data, "text", "label", 20, 7)
    shuffled = calibration._select_validation_rows(
        data.sample(frac=1, random_state=4), "text", "label", 20, 7
    )
    assert set(selected.text) == set(shuffled.text)
    assert selected.source_id.value_counts().to_dict() == {"a": 18, "b": 2}
    assert config_from_env(Config()).uncertainty_temperature_max_records is None


def test_batch_scores_share_generation_and_stop_at_each_eos() -> None:
    """One generation yields raw and scaled scores for mixed-length and empty outputs."""
    calls = []

    def generate(**kwargs: Any) -> SimpleNamespace:
        """Return different generation lengths in the same model call."""
        calls.append(kwargs)
        assert kwargs["input_ids"].shape == (3, 2)
        logits = torch.tensor([[0.0, -0.5, 1.5, 1.0]] * 3)
        return SimpleNamespace(
            sequences=torch.tensor([[0, 2, 1, 0], [0, 2, 3, 1], [0, 1, 0, 0]]),
            scores=(logits, logits, logits),
        )

    model = SimpleNamespace(generate=generate)
    scores = signals.compute_batch_signals(
        model,
        Tokenizer(),
        ["2 2 2", "3", "2"],
        device="cpu",
        max_source_length=2,
        max_new_tokens=8,
        temperatures=(1.0, 2.0),
    )
    assert len(calls) == 1
    assert [s.n_tokens for s in scores[1.0]] == [1, 2, 0]
    assert [s.prediction for s in scores[2.0]] == ["2", "2 3", ""]
    assert scores[2.0][1].mean_entropy > scores[1.0][1].mean_entropy
    assert scores[1.0][2].mean_logprob == signals._EMPTY_LOGPROB_SENTINEL


def test_failed_requested_fit_is_visible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A broken calibration cannot silently yield a successful calibrated comparison."""

    def fail(*args: Any, **kwargs: Any) -> None:
        """Simulate a calibration error before generation."""
        raise ValueError("invalid calibration input")

    monkeypatch.setattr(end_of_training, "fit_temperature_on_val", fail)
    rows = pd.DataFrame({"text": ["A"], "label": ["A"]})
    with pytest.raises(ValueError, match="invalid calibration input"):
        end_of_training.run_end_of_training_uncertainty(
            Config(),
            SimpleNamespace(generate=True),
            None,
            rows,
            val_df=rows,
            run_dir=tmp_path,
        )


def test_local_t5_scores_private_rows_and_only_uploads_aggregates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real HF forward and generate APIs work with private local files and artifact summaries."""
    from transformers import T5Config, T5ForConditionalGeneration

    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=4,
            d_model=8,
            d_ff=16,
            num_heads=2,
            d_kv=4,
            num_layers=1,
            num_decoder_layers=1,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        )
    ).train()
    model.generation_config.min_new_tokens = 1
    model.generation_config.suppress_tokens = [0]
    cfg = Config(
        max_source_length=4,
        max_target_length=2,
        max_label_count=1,
        label_code_length=1,
        max_target_length_buffer=0,
        per_device_eval_batch_size=2,
    )
    validation = pd.DataFrame(
        {
            "text": ["2", "2", "3"],
            "label": ["2", "2", "3"],
            "source_id": ["old", "old", "other"],
        }
    )
    heldout = pd.DataFrame(
        {
            "text": ["3", "2", "3 2"],
            "label": ["2", "3", "3"],
            "row_uid": ["x", "y", "z"],
        }
    )
    heldout["nullable_age"] = pd.Series([pd.NA, 10, 4], dtype="Int64")
    uploaded = []

    def upload(*, file_paths: list[Path], **kwargs: Any) -> None:
        """Record aggregate files and simulate a W&B outage."""
        uploaded.extend(p.name for p in file_paths)
        raise RuntimeError("unavailable")

    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(end_of_training, "_log_artifacts_to_wandb", upload)
    result = end_of_training.run_end_of_training_uncertainty(
        cfg,
        model,
        Tokenizer(),
        heldout,
        val_df=validation,
        run_dir=tmp_path,
        device="cpu",
    )
    assert model.training and result["temperature_applied"] and result["n_records"] == 3
    assert set(uploaded) == {"rc_curves.json", "temperature.json"}
    records = [
        json.loads(line)
        for line in Path(result["predictions_path"]).read_text().splitlines()
    ]
    assert [r["row_uid"] for r in records] == ["x", "y", "z"]
    assert all(r["n_tokens"] >= 1 for r in records)
    assert (tmp_path / "predictions.jsonl").stat().st_mode & 0o077 == 0
    assert (tmp_path / "test_rows.parquet").stat().st_mode & 0o077 == 0


def test_environment_calibration_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optional cap reaches the runtime and rejects invalid values."""
    monkeypatch.setenv("CODLLM_UNCERTAINTY_TEMPERATURE_MAX_RECORDS", "137")
    assert config_from_env().uncertainty_temperature_max_records == 137
    monkeypatch.setenv("CODLLM_UNCERTAINTY_TEMPERATURE_MAX_RECORDS", "0")
    with pytest.raises(ValueError, match="positive"):
        config_from_env()


def test_shared_pad_and_eos_preserves_real_eos_and_excludes_empty_reference() -> None:
    """The target mask identifies real EOS and which validation sources actually contributed."""

    class SharedPad(Tokenizer):
        """Pad a gold sequence with the very same token that marks its real ending."""

        pad_token_id = 1

        def __call__(
            self,
            texts: list[str] | None = None,
            *,
            text_target: list[str] | None = None,
            **kwargs: Any,
        ) -> dict[str, torch.Tensor]:
            """Return a trusted attention mask even when all IDs are special tokens."""
            if text_target is None:
                return super().__call__(texts, **kwargs)
            rows = {
                "2": ([2, 1, 1], [1, 1, 0]),
                "2 3": ([2, 3, 1], [1, 1, 1]),
                "empty": ([1, 1, 1], [0, 0, 0]),
            }
            ids, mask = zip(*(rows[target] for target in text_target), strict=True)
            return {
                "input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(mask),
            }

    frame = pd.DataFrame(
        {
            "text": ["2", "3", "2"],
            "label": ["2", "2 3", "empty"],
            "source_id": ["a", "b", "c"],
        }
    )
    fit = calibration.fit_temperature_on_val(
        Teacher(),
        SharedPad(),
        frame,
        device="cpu",
        text_column="text",
        label_column="label",
        batch_size=3,
        max_target_length=8,
        max_source_length=8,
    )
    assert fit.n_tokens == 5
    assert fit.n_records == fit.eligible_records == sum(fit.source_counts.values()) == 2
    assert fit.source_counts == {"a": 1, "b": 1}
