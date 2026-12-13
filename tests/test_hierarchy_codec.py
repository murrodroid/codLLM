import math

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from codllm.labels.hierarchy import build_codec


def tokenizer() -> PreTrainedTokenizerFast:
    tokens = ["<pad>", "</s>", "<unk>", "▁", "A", "B", "0", "1", ",", "."]
    raw = Tokenizer(
        models.BPE({token: i for i, token in enumerate(tokens)}, [], unk_token="<unk>")
    )
    raw.pre_tokenizer = pre_tokenizers.Metaspace()
    raw.decoder = decoders.Metaspace()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )


def test_hierarchy_round_trip_budgets_and_terminals() -> None:
    inventory = ("A00.000", "A00", "B01.111")
    tok = tokenizer()
    original = tok.encode("A00", add_special_tokens=False)
    codec = build_codec("hierarchy", inventory, tok, ",")
    assert tok.encode("A00", add_special_tokens=False) == original
    assert (
        codec.node_ids
        == build_codec("hierarchy", reversed(inventory), tokenizer(), ",").node_ids
    )
    paths = codec.encode_targets(["A00,A00.000"], max_length=8)
    assert codec.decode_batch([[tok.pad_token_id, *paths[0], -100]]) == ["A00,A00.000"]
    nodes = codec.node_ids
    assert codec.allowed([], 3) == [nodes["A"]]
    assert codec.allowed([nodes["A"]], 2) == [nodes["A00"]]
    prefix = [nodes["A"], nodes["A00"]]
    assert set(codec.allowed(prefix, 4)) == {codec.eos_id, codec.sep_id, nodes["A00.0"]}
    assert codec.allowed(prefix, 2) == [codec.eos_id]
    assert codec.allowed(prefix + [codec.eos_id, codec.pad_id], 1) == [codec.pad_id]
    with pytest.raises(ValueError, match="generation budget"):
        codec.allowed([], 2)
    with pytest.raises(ValueError, match="needs 8 tokens"):
        codec.encode_targets(["A00,A00.000"], 7)
    with pytest.raises(ValueError, match=r"absent.*\(2\).*B00"):
        codec.encode_targets(["B00,B00"], 10)


def test_legal_text_uses_contextual_separator_without_growing_tokenizer() -> None:
    tok = tokenizer()
    size = len(tok)
    codes = ["A00", "B01.111"]
    codec = build_codec("legal_text", codes, tok, ",")
    assert len(tok) == size
    for first in codes:
        for second in codes:
            text = f"{first},{second},{first}"
            (ids,) = codec.encode_targets([text], 32)
            assert ids == tok.encode(text, add_special_tokens=False) + [
                tok.eos_token_id
            ]
            assert codec.decode_batch([ids]) == [text]
            for i, token in enumerate(ids):
                assert token in codec.allowed(ids[:i], len(ids) - i)
    with pytest.raises(ValueError, match="Unrepresentable"):
        build_codec("legal_text", ["Z99.999"], tok, ",")


@pytest.mark.parametrize("root_weight", [1.0, 3.0])
def test_loss_masks_illegal_logits_weights_only_choices_and_resets_depth(
    root_weight: float,
) -> None:
    tok = tokenizer()
    codec = build_codec(
        "hierarchy", ["A00.000", "A00.001", "B01"], tok, ",", (root_weight, 1, 1, 1)
    )
    (target,) = codec.encode_targets(["A00.000,B01"], 12)
    labels = torch.tensor([target + [-100]])
    logits = torch.zeros((1, labels.shape[1], len(tok)), requires_grad=True)
    loss = codec.loss(logits, labels)
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    denominator = 2 * root_weight + 3
    assert logits.grad[0, 0, codec.node_ids["B"]].item() == pytest.approx(
        0.5 * root_weight / denominator
    )
    assert logits.grad[0, 3, codec.node_ids["A00.001"]].item() == pytest.approx(
        0.5 / denominator
    )
    assert logits.grad[0, 5, codec.node_ids["A"]].item() == pytest.approx(
        0.5 * root_weight / denominator
    )
    assert not logits.grad[0, :, tok.unk_token_id].any()
    assert not logits.grad[0, -1].any()
    assert not logits.grad[0, 1].any()


def test_no_active_decisions_produce_differentiable_zero() -> None:
    tok = tokenizer()
    codec = build_codec("hierarchy", ["A00.000"], tok, ",")
    labels = torch.tensor([[codec.node_ids["A"], codec.node_ids["A00"], -100]])
    logits = torch.randn((1, 3, len(tok)), requires_grad=True)
    with pytest.raises(ValueError, match="Missing EOS"):
        codec.loss(logits, labels)
    loss = codec.loss(logits, torch.full_like(labels, -100))
    assert loss.item() == 0
    loss.backward()
    assert not logits.grad.any()


def test_text_tokenizer_can_merge_last_digit_with_separator() -> None:
    raw = Tokenizer(
        models.BPE(
            {
                "<pad>": 0,
                "</s>": 1,
                "<unk>": 2,
                "▁": 3,
                "A": 4,
                "0": 5,
                "1": 6,
                ",": 7,
                "1,": 8,
            },
            [("1", ",")],
            unk_token="<unk>",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Metaspace()
    raw.decoder = decoders.Metaspace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="</s>", pad_token="<pad>", unk_token="<unk>"
    )
    for inventory in (["A00", "A01"], ["A01"]):
        codec = build_codec("legal_text", inventory, tok, ",")
        text = ",".join(["A01", *inventory, "A01"])
        (target,) = codec.encode_targets([text], 32)
        assert target == tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        for i, token in enumerate(target):
            assert token in codec.allowed(target[:i], len(target) - i)
        assert tok.decode(target, skip_special_tokens=True).replace(" ", "") == text
        assert codec.decode_batch([target]) == [text]

    merged_id = tok.convert_tokens_to_ids("1,")
    assert merged_id in target
    hierarchy = build_codec("hierarchy", ["A00", "A01"], tok, ",")
    (actions,) = hierarchy.encode_targets(["A01,A00"], 16)
    assert actions == [
        hierarchy.node_ids["A"], hierarchy.node_ids["A01"], hierarchy.sep_id,
        hierarchy.node_ids["A"], hierarchy.node_ids["A00"], hierarchy.eos_id,
    ]
    for pos, action in enumerate(actions):
        legal = hierarchy.allowed(actions[:pos], len(actions) - pos)
        assert action in legal
        assert merged_id not in legal


def test_loss_pads_unequal_sibling_sets_without_leaking_logits() -> None:
    tok = tokenizer()
    codec = build_codec("hierarchy", ["A00", "A00.0", "B01"], tok, ",")
    (target,) = codec.encode_targets(["A00"], 3)
    logits = torch.randn(
        (1, 3, len(tok)), generator=torch.Generator().manual_seed(7), requires_grad=True
    )
    root = [codec.node_ids["A"], codec.node_ids["B"]]
    endpoint = [codec.node_ids["A00.0"], codec.sep_id, codec.eos_id]
    expected = (
        -(
            logits[0, 0, root].log_softmax(0)[0]
            + logits[0, 2, endpoint].log_softmax(0)[2]
        )
        / 2
    )
    measured = codec.loss(logits, torch.tensor([target]))
    torch.testing.assert_close(measured, expected)
    torch.testing.assert_close(
        torch.autograd.grad(measured, logits)[0],
        torch.autograd.grad(expected, logits)[0],
    )
