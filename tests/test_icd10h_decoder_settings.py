"""Compatibility of opt-in decoder settings with legacy experiments."""

from dataclasses import asdict

import pytest

from codllm.config import Config, config_from_env
from codllm.evaluation.artifacts import training_recipe


def test_decoder_recipe_compatibility(monkeypatch):
    """Legacy, implicit, and decoding-only modes preserve old recipe identities."""
    monkeypatch.delenv("CODLLM_ICD10H_DECODER_MODE", raising=False)
    monkeypatch.delenv("CODLLM_ICD10H_DEPTH_WEIGHTS", raising=False)
    cfg = config_from_env()
    assert cfg.icd10h_decoder_mode is None
    original = asdict(cfg)
    original.pop("icd10h_decoder_mode")
    original.pop("icd10h_depth_weights")
    for mode in (None, "legacy", "legal_text"):
        cfg.icd10h_decoder_mode = mode
        assert training_recipe(asdict(cfg)) == training_recipe(original)
    monkeypatch.setenv("CODLLM_ICD10H_DECODER_MODE", "hierarchy")
    monkeypatch.setenv("CODLLM_ICD10H_DEPTH_WEIGHTS", "[1.5, 1.25, 1, 1]")
    recipe = training_recipe(asdict(config_from_env()))
    assert recipe["icd10h_depth_weights"] == [1.5, 1.25, 1, 1]
    assert recipe["icd10h_decoder_mode"] == "hierarchy"


@pytest.mark.parametrize(
    "raw", ["bad", "null", "[true,1,1,1]", "[0,1,1,1]", "[NaN,1,1,1]", "[1,-2,1,1]", "[1]", "3"]
)
def test_invalid_depth_weights(monkeypatch, raw):
    """Reject malformed or nonpositive depth weights at configuration time."""
    monkeypatch.setenv("CODLLM_ICD10H_DECODER_MODE", "hierarchy")
    monkeypatch.setenv("CODLLM_ICD10H_DEPTH_WEIGHTS", raw)
    with pytest.raises(ValueError, match="DEPTH_WEIGHTS"):
        config_from_env()


def test_decoder_modes_are_seq2seq_only(monkeypatch):
    """Explicit opt-ins reject a classifier or weights with ordinary decoding."""
    monkeypatch.setenv("CODLLM_ICD10H_DECODER_MODE", "other")
    with pytest.raises(ValueError, match="DECODER_MODE"):
        config_from_env()
    monkeypatch.setenv("CODLLM_ICD10H_DECODER_MODE", "legal_text")
    with pytest.raises(ValueError, match="seq2seq"):
        config_from_env(Config(model_task="sequence_classification"))
    monkeypatch.setenv("CODLLM_ICD10H_DEPTH_WEIGHTS", "[1,1,1,1]")
    with pytest.raises(ValueError, match="hierarchy"):
        config_from_env()


def test_decoder_does_not_change_prepared_split_cache(tmp_path):
    """Decoder changes share prepared text rows and the same cache directory."""
    from codllm.data import DataHandler

    cfg = Config(
        data_sources=[],
        data_raw_dir=str(tmp_path),
        label_harmonization_enabled=False,
        label_standardization_enabled=False,
    )
    handler = DataHandler(cfg)
    original = handler._build_prepared_splits_metadata()
    cfg.icd10h_decoder_mode = "hierarchy"
    cfg.icd10h_depth_weights = [2, 1, 1, 1]
    hierarchy = handler._build_prepared_splits_metadata()
    assert hierarchy == original
    assert handler._prepared_splits_cache_key(
        hierarchy
    ) == handler._prepared_splits_cache_key(original)
