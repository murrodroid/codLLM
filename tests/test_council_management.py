import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from codllm.config import Config
from codllm.evaluation.artifacts import training_recipe
from codllm.evaluation.provenance import content_digest
from codllm.inference.council_manifest import MemberSpec, create_council, load_council


def members(root: Path) -> list[MemberSpec]:
    result = []
    for i in range(3):
        run = root / str(i)
        checkpoint = run / "finetune" / "checkpoint-1"
        checkpoint.mkdir(parents=True)
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (
            PreTrainedTokenizerFast,
            T5Config,
            T5ForConditionalGeneration,
        )

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel({"pad": 0, "eos": 1, "unk": 2}, unk_token="unk")
            ),
            pad_token="pad",
            eos_token="eos",
            unk_token="unk",
        )
        T5ForConditionalGeneration(
            T5Config(
                vocab_size=3,
                d_model=8,
                d_ff=16,
                num_heads=2,
                num_layers=1,
                num_decoder_layers=1,
                decoder_start_token_id=0,
                eos_token_id=1,
                pad_token_id=0,
            )
        ).save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        cfg = asdict(
            Config(
                label_separator=" | ",
                label_harmonization_enabled=False,
                label_standardization_enabled=False,
                max_target_length=4,
                max_label_count=1,
            )
        )
        cfg["device"] = str(cfg["device"])
        pub = run / "publication"
        pub.mkdir()
        (pub / "effective_config.json").write_text(json.dumps(cfg))
        contract = pub / "contract.json"
        contract.write_text(
            json.dumps({"training_recipe_digest": content_digest(training_recipe(cfg))})
        )
        result.append(MemberSpec(f"member-{i}", checkpoint, contract))
    return result


def test_manifest(tmp_path):
    path = tmp_path / "c.json"
    specs = members(tmp_path)
    m = create_council(path, specs, specs[0].id)
    assert load_council(path).council_id == m.council_id
    with pytest.raises(FileExistsError):
        create_council(path, specs, specs[0].id)
    with pytest.raises(ValueError):
        create_council(tmp_path / "bad", [specs[0], specs[0]], specs[0].id)
    other = tmp_path.parent / (tmp_path.name + "-moved")
    shutil.copytree(tmp_path, other)
    assert load_council(other / "c.json").council_id == m.council_id
    (specs[0].checkpoint / "vocab.txt").write_text("changed")
    with pytest.raises(ValueError):
        load_council(path)


def test_shared_blocks_and_malformed(tmp_path):
    from codllm.inference.council import select_disagreements, summarize_votes

    m = create_council(tmp_path / "c.json", members(tmp_path), "member-0")
    predictions = [
        ["A23.001", "A23.002", "A23.003"],
        ["A23.001 | B10.000", "A23.002", "A23.003"],
        ["A23.001", "A23.001", "A23.001 | junk"],
    ]
    evidence = pd.DataFrame(
        [
            {
                "council_id": m.council_id,
                "row_id": str(i),
                "member_id": member.id,
                "prediction": raw,
            }
            for i, row in enumerate(predictions)
            for member, raw in zip(m.members, row, strict=True)
        ]
    )
    result = summarize_votes(evidence, m)
    assert result.common_blocks.tolist() == [["A23"], ["A23"], []]
    assert result.block_unanimous.tolist() == [True, False, False]
    assert result.majority.tolist() == [None, None, ["A23.001"]]
    selected, votes = select_disagreements(
        result, evidence, kind="block_only", block="A23"
    )
    assert selected.row_id.tolist() == ["0"] and len(votes) == 3
    with pytest.raises(ValueError):
        summarize_votes(evidence.iloc[:-1], m)


def test_bundle_replay_and_inspect(tmp_path, monkeypatch, capsys):
    import sys

    from codllm.inference import cli, council_run
    from codllm.uncertainty import scored_inference

    path = tmp_path / "manifest.json"
    specs = members(tmp_path)
    argv = ["codllm", "council", "create", "--out", str(path), "--primary", specs[0].id]
    for member in specs:
        argv.extend(
            [
                "--member",
                member.id,
                str(member.checkpoint),
                str(member.training_contract),
            ]
        )
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    manifest = load_council(path)
    column = manifest.members[0].config().dataset_text_column
    source = tmp_path / "inputs.jsonl"
    pd.DataFrame({column: ["same", "same"], "record_id": ["r1", "r2"]}).to_json(
        source, orient="records", lines=True
    )
    import torch

    monkeypatch.setattr(
        scored_inference, "load_frozen_coder", lambda cfg: (torch.nn.Linear(1, 1), None)
    )

    def score(cfg, model, tokenizer, frame):
        i = int(Path(cfg.hf_model).parents[1].name)
        return pd.DataFrame(
            {"prediction": [f"A23.00{i}"] * len(frame)}, index=frame.index
        )

    monkeypatch.setattr(scored_inference, "score_frame", score)
    out = tmp_path / "bundle"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codllm",
            "council",
            "predict",
            "--manifest",
            str(path),
            "--input",
            str(source),
            "--out",
            str(out),
        ],
    )
    cli.main()
    with pytest.raises(FileExistsError):
        cli.main()
    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "codllm",
            "council",
            "inspect",
            "--manifest",
            str(path),
            "--bundle",
            str(out),
            "--kind",
            "block_only",
            "--block",
            "A23",
        ],
    )
    cli.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["row_id"] for r in rows] == ["r1", "r2"]
    assert all(len(r["members"]) == 3 and r["majority"] is None for r in rows)
    with (out / "members.parquet").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError):
        council_run.replay_council(manifest, out)


def test_integrity_regressions(tmp_path, monkeypatch):
    from codllm.evaluation.campaign_analysis import file_sha256
    from codllm.inference.council_run import predict_bundle, replay_council

    m = create_council(tmp_path / "manifest", members(tmp_path), "member-0")
    data = json.loads(m.path.read_text())
    data["detector_sha256"] = "missing"
    from codllm.inference.council_manifest import _identity

    data["council_id"] = _identity(data)
    bad = tmp_path / "bad-manifest"
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_council(bad, verify_files=False)
    out = tmp_path / "scored"
    frame = pd.DataFrame({"id": ["0017"], "text": ["example"]})
    predict_bundle(m, frame, out, id_column="id")
    idx = out / "index.json"
    original = idx.read_text()
    for change in ("input", "policy"):
        data = json.loads(original)
        if change == "input":
            data["input_sha256"] = "wrong"
        else:
            data["generation"]["member-0"]["max_new_tokens"] = 1
        idx.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            replay_council(m, out)
    data = json.loads(original)
    path = out / "decisions.parquet"
    decisions = pd.read_parquet(path)
    decisions["row_id"] = "other"
    decisions.to_parquet(path)
    data["files"]["decisions"] = file_sha256(path)
    idx.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        replay_council(m, out)


@pytest.mark.parametrize("ext", ["csv", "jsonl"])
def test_strict_external_ids(tmp_path, ext):
    from codllm.inference.io import load_inference_inputs

    path = tmp_path / f"rows.{ext}"
    frame = pd.DataFrame({"record_id": ["01", "1", "NA"], "text": ["a", "b", "c"]})
    if ext == "csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_json(path, lines=True, orient="records")
    assert load_inference_inputs(
        path, "text", strict_id="record_id"
    ).record_id.tolist() == ["01", "1", "NA"]


def test_curation_and_registry_compatibility(tmp_path):
    specs = members(tmp_path)
    for i, member in enumerate(specs):
        pub = member.training_contract.parent
        config_path = pub / "effective_config.json"
        cfg = json.loads(config_path.read_text())
        cfg["label_standardization_enabled"] = True
        config_path.write_text(json.dumps(cfg))
        member.training_contract.write_text(
            json.dumps({"training_recipe_digest": content_digest(training_recipe(cfg))})
        )
        (pub / "processing_metadata.json").write_text(
            json.dumps(
                {
                    "label_standardization": {
                        "rules_file": {"exists": True, "sha256": str(i)},
                        "overrides_file": {"exists": False},
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="curation"):
        create_council(tmp_path / "manifest", specs, "member-0")


def test_member_failure_never_publishes_partial_council(tmp_path, monkeypatch):
    from codllm.inference import council_run

    m = create_council(tmp_path / "manifest", members(tmp_path), "member-0")
    calls = []

    def fail_second(manifest, member, inputs):
        calls.append(member.id)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return pd.DataFrame({"prediction": ["A23.001"]}), member.generation

    monkeypatch.setattr(council_run, "_score_member", fail_second)
    out = tmp_path / "incomplete"
    with pytest.raises(RuntimeError, match="interrupted"):
        council_run.predict_bundle(
            m, pd.DataFrame({"id": ["0017"], "text": ["x"]}), out, id_column="id"
        )
    assert calls == ["member-0", "member-1"] and not out.exists()


def test_votes_are_order_independent_and_each_member_votes_once(tmp_path):
    from codllm.inference.council import summarize_votes

    m = create_council(tmp_path / "manifest", members(tmp_path), "member-0")
    rows = pd.DataFrame(
        {
            "council_id": m.council_id,
            "member_id": [s.id for s in m.members],
            "row_id": "0017",
            "prediction": ["B10.000 | A23.001 | A23.001", "A23.001 | B10.000", ""],
        }
    )
    decision = summarize_votes(rows.sample(frac=1, random_state=7), m).iloc[0]
    assert decision.majority == ["A23.001", "B10.000"]
    assert decision.invalid_members == 1 and decision.primary_exact_support == 2 / 3
    assert decision.block_votes == [
        {"block": "A23", "votes": 2},
        {"block": "B10", "votes": 2},
    ]
