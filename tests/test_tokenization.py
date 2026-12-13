"""Fast unit tests for tokenization helpers and source_id plumbing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import pytest

from codllm.data.tokenization import (
    TokenizedSeq2SeqDataset,
    _tokenize_dataframe,
    _tokenize_dataframe_for_sequence_classification,
)


class _StubTokenizer:
    """Tokenizer stub: emits one int per character as fake input_ids."""

    def __call__(
        self,
        sources: list[str] | None = None,
        text_target: list[str] | None = None,
        max_length: int | None = None,
        truncation: bool = True,
    ) -> dict[str, list[Any]]:
        target = text_target if text_target is not None else sources
        assert target is not None
        ids = [[i for i, _ in enumerate(text)] for text in target]
        attn = [[1] * len(seq) for seq in ids]
        return {"input_ids": ids, "attention_mask": attn}


@dataclass
class _StubConfig:
    publication_eval_enabled: bool = False
    """Minimal config exposing only the fields the tokenization helpers use."""

    max_source_length: int = 32
    dataset_text_column: str = "text"
    dataset_label_column: str = "label"


class TestTokenizedSeq2SeqDataset:
    def test_stores_source_ids_when_provided(self) -> None:
        ds = TokenizedSeq2SeqDataset(
            {"input_ids": [[1], [2]]},
            source_ids=["a", "b"],
        )
        assert ds.source_ids == ["a", "b"]

    def test_default_source_ids_is_none(self) -> None:
        ds = TokenizedSeq2SeqDataset({"input_ids": [[1], [2]]})
        assert ds.source_ids is None

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="source_ids length"):
            TokenizedSeq2SeqDataset({"input_ids": [[1], [2]]}, source_ids=["only_one"])

    def test_getitem_excludes_source_ids(self) -> None:
        """Per-row dicts must not contain string source_ids (collator-incompatible)."""
        ds = TokenizedSeq2SeqDataset(
            {"input_ids": [[1, 2], [3, 4]]},
            source_ids=["a", "b"],
        )
        item = ds[0]
        assert "source_id" not in item
        assert item == {"input_ids": [1, 2]}


class TestTokenizeDataframeSourceIds:
    def test_extracts_source_ids_from_dataframe(self) -> None:
        cfg = _StubConfig()
        tokenizer = _StubTokenizer()
        df = pd.DataFrame(
            {
                "text": ["alpha", "beta"],
                "label": ["A", "B"],
                "source_id": ["copenhagen", "amsterdam"],
            }
        )

        ds = _tokenize_dataframe(cfg, tokenizer, df, target_max_length=8)

        assert ds.source_ids == ["copenhagen", "amsterdam"]

    def test_works_when_source_id_column_missing(self) -> None:
        cfg = _StubConfig()
        tokenizer = _StubTokenizer()
        df = pd.DataFrame({"text": ["alpha"], "label": ["A"]})

        ds = _tokenize_dataframe(cfg, tokenizer, df, target_max_length=8)

        assert ds.source_ids is None

    def test_classification_path_extracts_source_ids(self) -> None:
        cfg = _StubConfig()
        tokenizer = _StubTokenizer()
        df = pd.DataFrame(
            {
                "text": ["alpha", "beta"],
                "label": ["A", "B"],
                "source_id": ["copenhagen", "amsterdam"],
            }
        )

        ds = _tokenize_dataframe_for_sequence_classification(
            cfg=cfg, tokenizer=tokenizer, dataframe=df, label2id={"A": 0, "B": 1}
        )

        assert ds.source_ids == ["copenhagen", "amsterdam"]


def test_hierarchy_targets_in_both_dataset_routes_and_metrics() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from codllm.config import Config
    from codllm.data.tokenization import prepare_training_dataset
    from codllm.labels.hierarchy import build_codec
    from codllm.metrics import build_exact_match_accuracy_metric

    base = Tokenizer(
        models.WordLevel(
            {"<pad>": 0, "</s>": 1, "<unk>": 2, "record": 3}, unk_token="<unk>"
        )
    )
    base.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=base, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    tok.icd10h_codec = build_codec("hierarchy", ["A00", "B01.111"], tok, ",")
    cfg = Config(max_label_count=2, label_separator=",")
    table = pd.DataFrame({"text": ["record"], "label": ["A00,B01.111"]})
    expected = tok.icd10h_codec.encode_targets(table.label, 12)[0]

    class MappedDataset:
        column_names = ("text", "label")

        def map(self, preprocess, *, batched, remove_columns):
            assert batched and remove_columns == self.column_names
            return TokenizedSeq2SeqDataset(preprocess(table.to_dict("list")))

    for dataset in (table, MappedDataset()):
        sample = prepare_training_dataset(cfg, tok, dataset, 12)[0]
        assert sample["input_ids"] == [3]
        assert sample["labels"] == expected
    metric = build_exact_match_accuracy_metric(tok, max_label_count=2)
    result = metric(([[tok.pad_token_id, *expected]], [[*expected, -100]]))
    assert result["exact_match"] == 1


def test_legal_text_keeps_legacy_labels_outside_generation_inventory() -> None:
    from types import SimpleNamespace

    from codllm.metrics import build_exact_match_accuracy_metric

    class Tokenizer(_StubTokenizer):
        pad_token_id = 0

        def __len__(self) -> int:
            return 10

        def batch_decode(self, sequences, *, skip_special_tokens):
            assert sequences == [[8]]
            return ["B00"]

    tokenizer = Tokenizer()

    def decode_generated(sequences):
        assert sequences == [[7]]
        return ["A00"]

    tokenizer.icd10h_codec = SimpleNamespace(
        mode="legal_text", decode_batch=decode_generated
    )
    frame = pd.DataFrame({"text": ["record"], "label": ["B00"]})
    data = _tokenize_dataframe(_StubConfig(), tokenizer, frame, target_max_length=8)
    assert data[0]["labels"] == [0, 1, 2]
    metrics = build_exact_match_accuracy_metric(tokenizer)(([[7]], [[8]]))
    assert metrics["accuracy"] == 0
