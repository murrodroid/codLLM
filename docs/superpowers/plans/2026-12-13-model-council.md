# Model Council Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a replayable model council that exposes exact and partial ICD10h agreement, then quantify its contribution to error review.

**Architecture:** Freeze council membership in a manifest, generate member evidence through the existing scorer, and aggregate that evidence with one pure function. The application and offline experiment consume the same rows. The paper experiment adds a small correctness model and paired archive analysis.

**Tech Stack:** Python, existing pandas/Parquet, Transformers/PyTorch, scikit-learn, pytest and uv.

**Spec:** [Backend contract and proposed paper protocol](../specs/2026-12-13-model-council.md)

## Global Constraints

- Use local frozen unquantized seq2seq checkpoints. Synthetic CPU tests must work offline.
- Preserve existing single-model commands, prediction semantics, config defaults and published analyses.
- Put runtime defaults in Config and config_from_env when adding runtime options. Council membership, version and fingerprints are artifact data. Offline study settings belong in its analysis Config.
- Keep manifests, predictions, fitted detectors and draws private. Publish aggregate evidence only.
- Follow the spec's full-denominator voting rule, malformed-output policy, fixed primary and frozen evaluation protocol.

## Review Focus

- A relocated checkpoint with changed tokenizer bytes must fail verification (task 1).
- A shared block in a multi-cause output must remain distinguishable from identical block sets (task 2).
- A missing member or interrupted write must never appear as a smaller complete council (task 3).
- A correctness detector fitted on overlapping donor groups must be rejected (task 4).
- A large tie or duplicated cause phrase must not inflate paired evidence (task 5).

---

## File map

Create three backend modules in src/codllm/inference/ — council_manifest.py for identity, council.py for votes and filtering, and council_run.py for loading, scoring, replay and the file command. Extend inference/cli.py for command dispatch. Share the existing block projection in metrics.py. Add uncertainty/council_correctness.py for fitting and evaluation/council_analysis.py for outcomes. Use experiments/publication_council.py as the private study entrypoint. Each task below names its tests. No service, database, new package dependency or frontend is needed for this design.

### Task 1 — Create and verify membership

**Files** — Create src/codllm/inference/council_manifest.py and tests/test_council_manifest.py. Reuse evaluation/cli.py checkpoint_digest and uncertainty/scored_inference.py generation_identity.

**Interfaces** — Frozen MemberSpec(id, checkpoint, training_contract), paths typed Path. create_council(path: Path, members: list[MemberSpec], primary: str, *, primary_detector: Path | None = None) -> CouncilManifest. load_council(path: Path) -> CouncilManifest. The typed manifest exposes ordered members, primary, council_id and resolved effective member settings.

- [ ] Write test_manifest_roundtrip_and_tamper. Assert two IDs round-trip after copying a whole fixture directory; changing tokenizer bytes raises ValueError. Parameterize duplicate IDs, duplicate checkpoint digests, unknown primary, fewer than two members, missing input contract, incompatible registry, unsupported version and existing destination. Use local random checkpoint fixtures.
- [ ] Run `uv run pytest tests/test_council_manifest.py -q`; expect failure at missing module.
- [ ] Implement the interfaces above with schema_version=1. Verify training/preprocessing/registry artifacts against their identities. Hash tokenizer resources used by the loader even if checkpoint_digest omits their suffix. Derive generation identity from the actual loaded model at score time and check it against the frozen policy. Verify optional detector digest. Publish once using a complete sibling temp file and exclusive destination creation.
- [ ] Repeat the test command; expect all cases to pass.
- [ ] Commit the manifest module and its tests as one change.

### Task 2 — Aggregate and inspect disagreements without a model

**Files** — Create src/codllm/inference/council.py and tests/test_council_votes.py. Expose the existing _chapter_block_codes implementation as chapter_block_codes in src/codllm/metrics.py and update its callers.

**Interfaces** — summarize_votes(evidence: pd.DataFrame, manifest: CouncilManifest) -> pd.DataFrame. select_disagreements(decisions: pd.DataFrame, evidence: pd.DataFrame, *, kind: Literal["exact","block_only","no_majority"] = "exact", block: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]. The optional block filters to blocks shared by every member and intersects with kind. Evidence columns are council_id, row_id, member_id, prediction (raw), invalid_tokens, valid_codes, plus native score columns. Return decision fields from the spec and the normalized raw token set for each member in evidence. Use sorted arrays for set-valued fields and descending vote count then lexicographic value for histograms.

- [ ] Write test_council_votes using the four worked examples in the spec. Assert nullable majority, common blocks, block-set unanimity and invalid counts exactly. Add reordered/duplicate codes, empty output, 2–2 tie, missing or duplicate member, mixed council IDs and unknown member. Filter the first example for block_only/A23 and assert three attributed evidence rows.
- [ ] Run `uv run pytest tests/test_council_votes.py -q`; expect failure at import.
- [ ] Implement the two interfaces. Parse raw output through inference.decoding.parse_model_output when forming evidence; use the raw emission for the scientific target. Count sets once per member and preserve full denominator for invalid votes. For disagreement-only replay from raw exports, prepare the same evidence columns as the live scorer.
- [ ] Repeat that test command and run `uv run pytest tests/ -k 'chapter_block' -q`; expect passing checks.
- [ ] Commit the votes, shared projection and tests.

### Task 3 — Run and replay a council from the normal inference entry point

**Files** — Create src/codllm/inference/council_run.py and tests/test_council_run.py. Modify src/codllm/inference/cli.py. Reuse inference/io.py, uncertainty/scored_inference.py and the optional inference/pipeline.py detector path.

**Interfaces** — score_council(manifest: CouncilManifest, inputs: pd.DataFrame, *, id_column: str) -> tuple[pd.DataFrame, pd.DataFrame] returns decisions and evidence. replay_council(manifest: CouncilManifest, directory: Path) returns the same pair from a verified bundle. Provide CLI forms under `uv run python -m codllm.inference council`: `create --member ID CHECKPOINT CONTRACT` (repeatable) `--primary ID [--primary-detector PATH] --out MANIFEST`; `predict --manifest M --input I --out DIR`; `inspect --manifest M --bundle DIR --kind block_only --block A23` (kind choices as task 2, optional block). Inspect emits JSONL decisions with nested member evidence, suitable for a later review client.

- [ ] Write test_council_run_and_replay. Use two local tiny models or controlled loaders, shuffle member evidence rows, and assert byte-equivalent canonical decisions keyed by row ID. Verify duplicate external IDs fail, duplicate text with distinct IDs survives, member two failure leaves no completed bundle, tampered evidence fails, two attempts cannot overwrite one another and ordinary single-model CLI still works.
- [ ] Run `uv run pytest tests/test_council_run.py -q`; expect failure on missing command/API.
- [ ] Wire the commands. Read model-ready input using the existing file loader. Score all rows for one member before loading the next, reusing score_frame and its exact-input deduplication. Use a scoped loader so exceptions release model and tokenizer references. Return evidence in input/member order. Persist decisions.parquet, members.parquet and a versioned checksum index with input identity and generation identities under a unique sibling staging directory; publish by atomic rename into a new destination. Verify the complete index and all row/member keys before replay. The offline importer must certify the same identities or rescore from the checkpoint.
- [ ] Run `uv run pytest tests/test_council_run.py tests/test_inference.py -q`; expect both paths to pass. Exercise create → predict → inspect on a CPU fixture.
- [ ] Commit runner, CLI dispatch and tests.

### Task 4 — Fit the matched primary-error detectors

**Files** — Create src/codllm/uncertainty/council_correctness.py and tests/test_council_correctness.py. Reuse exact_set_targets, CorrectnessEstimator.load/predict and evaluation.bootstrap.group_indices.

**Interfaces** — CouncilRanker.fit(donors: pd.DataFrame, manifest: CouncilManifest, primary_detector: CorrectnessEstimator) -> CouncilRanker. predict(rows: pd.DataFrame) -> pd.DataFrame returns primary_p, primary_only_p, augmented_p and vote_support. save(path: Path) and load(path: Path, manifest: CouncilManifest) preserve identity and feature order. Input is task 2 decisions joined one-to-one with primary scores and processed input; only fit receives labels and frozen provenance. Expose optional ranking as a separate backend call after score_council.

- [ ] Write test_ranker_targets_and_lineage. A confident A23.001 plus junk must have target zero against A23.001. Assert input without labels can predict, reordered rows preserve keyed scores, changing primary or membership fails loading, donor overlap including linked records fails fitting, either one-class fit/calibration half fails clearly, and save/load gives identical probabilities.
- [ ] Run `uv run pytest tests/test_council_correctness.py -q`; expect import failure.
- [ ] Implement the interfaces and the spec's exact feature list, group split, transform and two fits. Persist donor manifest digests, actual group assignment, both class counts, software and estimator identities; verify provenance against donor and coder contracts before fitting. Keep the primary target explicit in serialized output.
- [ ] Repeat the command; expect pass on CPU with synthetic donors.
- [ ] Commit the detector and tests.

### Task 5 — Produce the paper analysis and audit ledger

**Files** — Create src/codllm/evaluation/council_analysis.py, experiments/publication_council.py and tests/test_council_analysis.py. Reuse evaluation/bootstrap.py, uncertainty/comparison.py and experiments/publication_correctness.py for verified inputs, weighted ranks and reporting. Extend docs/publication/reference/figures/create.py when aggregate measurements exist.

**Interfaces** — council_report(rows: pd.DataFrame, *, config: Config) -> dict returns archive effects, equal-archive summary, calibration bins, vote/block strata, size and coding comparisons defined in the spec. Study CLI `uv run python -m experiments.publication_council --study STUDY.toml --stage audit|fit|report --out DIR`. Study TOML names discovery/development/confirmatory archives, donor and target bundle/reference paths, primary-estimator paths, fixed seeds and selected trio. Offline Config inherits the existing bootstrap defaults. Audit emits eligibility, missing artifacts, overlaps and contract checks before any scores.

- [ ] Write test_primary_effect_and_ties. On ten rows with two review slots, moving one additional primary error into review gives +100 per 1,000. Add unequal-sized archives with effects +100 and 0 (mean +50), repeated connected groups, boundary ties, empty rate denominators and shuffled UIDs. Assert same weights across methods, preserved group links, null undefined rates, unchanged results on keyed reordering, and six fixed-primary trios for five members. Assert projection-only unanimity is counted separately and majority abstentions remain in coverage denominators.
- [ ] Run `uv run pytest tests/test_council_analysis.py -q`; expect import failure.
- [ ] Implement audit, fit and report using the frozen spec. Validate digests and align via the original contracts before joining. Emit private paired counts, queue membership and the protocol ledger plus aggregate CSV/JSON; generate the risk–coverage figure and 20% table solely from aggregates. Label any discovery results exploratory. An empty confirmatory roster yields an explicit “no confirmatory estimate.”
- [ ] Run `uv run pytest tests/test_council_analysis.py tests/test_publication_bootstrap.py -q`, then `uv run pytest tests/` and `uv run ruff check src/codllm experiments/publication_council.py tests/`. Verify the synthetic end-to-end report reproduces the hand calculation, the aggregate files contain no raw rows and all new tests pass.
- [ ] Commit the analysis and tests. Freeze the reviewed study ledger before HPC training or scoring. Record measured results later in the existing publication results/reference documents.
