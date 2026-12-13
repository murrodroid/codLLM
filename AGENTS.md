> Guidance for autonomous coding agents
> Read this before writing, editing, or executing anything in this repo.

# Relevant commands

* The project uses `uv` for management of virtual environments. This means:
  * To install packages, use `uv add <package-name>`.
  * To run Python scripts, use `uv run <script-name>.py`.
  * To run other commands related to Python, prefix them with `uv run `, e.g., `uv run <command>`.
  * To run training locally, use `uv run python -m codllm.training`.
  * To run inference locally, use `uv run python -m codllm.inference`.
  * From the laptop repository root, `uv run connect --lucas` opens the shared HPC SSH connection;
    `--status` checks remote responsiveness without authenticating, and `--disconnect` explicitly closes it.
    Profiles live in `hpc/ssh_profiles.toml`; see `docs/hpc_connection.md`. This uses existing keys and leaves
    password/passphrase prompts to SSH. Never collect credentials or silently delete stale sockets.
  * For interactive HPC analysis/debugging, open an SSH terminal through the existing shared connection and type
    `a100sh` on the login node. This requests an interactive `gpua100i` allocation and opens an A100-node shell;
    wait for dispatch and record the job ID. On that node, `cd ~/codLLM` and source `hpc/env.sh` before any `uv`
    command; prefer `uv run --no-sync`. These are shared nodes: respect assigned devices and use them only while
    actively working. Always `exit` the A100 shell after use, verify that your interactive job ended, then close
    your SSH client. Never leave a floating interactive allocation or background analysis process. The shared SSH
    master is separate; do not disconnect it while other clients may be using it. See `docs/hpc_connection.md`.
* The project uses `pytest` for testing. To run tests, use `uv run pytest tests/`.
* The project uses `ruff` for linting and formatting:
    * To format code, use `uv run ruff format .`.
    * To lint code, use `uv run ruff check . --fix`.
* The project uses `invoke` for task management. To see available tasks, use `uv run invoke --list` or refer to the
    `tasks.py` file.
  * To sync dependencies, use `uv run invoke sync`.
  * To list experiment specs, use `uv run invoke experiments.list`.
  * To inspect expanded experiment runs, use `uv run invoke experiments.plan --config <path>`.
  * To list configured LSF profiles, use `uv run invoke hpc.profiles`.
  * To inspect uv/cache paths before HPC work, source `hpc/env.sh` and run `bash hpc/storage-check.sh`.
    If invoke is already installed, `uv run --no-sync invoke hpc.storage` provides the same check.
  * To inspect processed-data and prepared-split caches, use
    `uv run invoke maintenance.data-cache`. To clear those caches, use
    `uv run invoke maintenance.clear-data-cache --yes`; without `--yes` it only prints a dry run. Use `--locks` only
    when no jobs are building or reading dataset caches.
  * To inspect broad storage usage, use `uv run invoke maintenance.status`. This reports shared filesystem capacity for
    the workspace, profile/home, and configured HPC storage roots, DTU quota lines when `getquota_zhome.sh`,
    `getquota_work1.sh`, or `getquota_work3.sh` are available, plus storage usage by code, raw data, processed data,
    model outputs, generated jobs/logs, runtime caches, managed HPC runtime roots, uncategorized run-storage usage, the
    largest direct children of the run-storage root, large siblings under the configured HPC storage folder, and quota
    gaps when DTU reports more quota usage than is visible below the configured storage folder. Treat `filesystem_*`
    values as shared capacity only; capacity failures on DTU HPC usually correspond to the separate `quota:` line.
  * Maintenance data-cache, clear-data-cache, clear-cache, status, and hpc-env tasks should normally inspect the
    current environment after `hpc/env.sh` has been sourced on HPC. Use user shortcuts such as `--lucas` or
    `--user lucas` only when the HPC storage environment is not already set; Lucas's shortcut resolves to
    `/work3/s234805` and `/work3/s234805/codllm`.
  * To clear broad generated caches and outputs, use `uv run invoke maintenance.clear-cache --standard` for generated
    paths unused for 14+ days, or `uv run invoke maintenance.clear-cache --aggressive` for all maintenance-managed
    generated paths. Both modes dry-run unless `--yes` is passed. These policies still protect raw data, source code,
    tracked experiment specs, and generic profile caches. Use `--locks` only when no jobs are building or reading
    dataset caches; with `--aggressive --locks --yes`, prepared-split roots and their lock files are removed before the
    next build regenerates them. Aggressive cleanup may also remove managed HPC runtime roots under `$RUN_STORAGE_DIR`,
    including `cache/`, `.venv/`, and `python/`, because uv and the job bootstrap can regenerate them.
  * To check generated-output git hygiene before pushing, use `uv run invoke maintenance.git-hygiene`. To write a
    local git status/recent-commit snapshot, use `uv run invoke maintenance.git-snapshot`; snapshots are written under
    ignored `logs/git/`.
  * To inspect HPC cache/storage environment hygiene through the maintenance package, use
    `uv run --no-sync invoke maintenance.hpc-env`.
  * To prebuild processed-data and prepared-split caches for an experiment spec on HPC, use
    `uv run invoke hpc.build --config <path> --profile <profile> --user <lucas|elias>`. Use the same profile and user
    alias intended for `hpc.submit`. By default this builds all expanded runs; pass `--sweep-index <n>` to build one
    run.
  * To generate and submit an LSF job, use
    `uv run invoke hpc.submit --config <path> --profile <profile> --user <lucas|elias>`.
    Both `hpc.build` and `hpc.submit` also accept shortcut flags such as `--lucas`.
  * To generate an LSF job without submitting it, add `--dry-run`.
  * Publication response curves and Bayesian-search setup live under `runs/publication/`; read its `README.md` before
    submitting. Create a native W&B sweep with `uv run --no-sync invoke experiments.bayes-create`, then submit
    single-trial agent waves with `uv run --no-sync invoke hpc.bayes-submit --sweep-id <entity/project/sweep-id>`.
    Bayesian agent jobs deliberately run one trial per allocation and do not use duration-based auto-resume.
* The project uses `pre-commit` for managing pre-commit hooks. To run all hooks on all files, use
    `uv run pre-commit run --all-files`. For more information, refer to the `.pre-commit-config.yaml` file.

Publication v1 uses `runs/publication/protocol_v1.toml`; preserve the completed curve specs and legacy
`base.toml`. Stage specifications and shared build/submission commands live in
`docs/publication/reference/commands.md`.
`invoke publication.audit` writes a score-blind inventory; `publication.approve --stage
<source_pair|recipe|reduced|final> --note "..."` records reviewed decisions; `publication.report --root <path>`
recovers selected-checkpoint scalars; `publication.bootstrap --first <parquet> --second <parquet>` compares
aligned predictions. Do not approve scientific phase gates without the user's actual review/decision.
`publication.analyze --root <publication-v1-root> --output <analysis-directory>` verifies frozen original
label coverage and analyzes all 32 completed Phase 1 models (144 paired comparisons). Analysis defaults
live in the offline `evaluation.bootstrap.Config` / `evaluation.campaign_analysis.Config`, not training
recipe settings. Both analyze/bootstrap accept `--replicates`, `--seed`, and
`--weighting bayesian|multinomial` (default: 10,000 draws, seed 777, Bayesian). Bayesian weights are shared
Dirichlet(1,...,1) weights on connected global COD/source-record groups; report 95% Bayesian intervals
explicitly, not training-seed confidence intervals. Ordinary multinomial resampling is retained as a
sensitivity analysis; recompute the published metrics and report fixed-label-support sensitivity separately.
Rare labels can disappear from ordinary draws. Neither method corrects validation selection or estimates
future-archive/seed variation. Preserve existing metric semantics and original audit snapshots.
Keep raw predictions, manifests, and cached bootstrap draws on HPC; only aggregate ledgers/tables/figures
belong under `docs/publication/reference/`. Reject unpaired rows/record links and changed artifact checksums.
Do not reconstruct legacy splits or invent intervals when original prediction/partition artifacts are absent.
Candidate/language/reduced-protocol edits invalidate recorded approvals. Never silently overwrite a
completed recipe's output root to rerun different settings.
Phase 2 (2026-10-19) is plain fine-tuning versus a Phase 1-selected enhanced recipe, not the previous
4-/48-epoch source comparison. `source_transfer_pilot.toml` launches four cells and
`source_transfer_validation.toml` launches six, under new `source-comparison/{selected,plain}/<archive>/`
roots. `source_comparison_selected.toml` inherits the provisional candidate and owns shared Phase 2
overrides; `source_comparison_plain.toml` inherits that policy and disables task pretraining, floor
balancing, synthetic multi-COD, base perturbation, and masterlist injection. Keep the backbone,
original partitions, natural multi-COD rows, cleaning, inputs, and fine-tuning policy matched.
Lucas approved the four Copenhagen/Belgium pilots on 2026-10-20: floor 0, synthesis .30, pretraining 48,
COD-only, seed 777, patience 20, unchanged max 120/cosine schedule for both arms. Lucas requested the remaining six
Amsterdam/Madrid/Ipswich runs on 2026-10-28 with the unchanged recipe. Check recorded scheduler status before any
repeat submission. Review recipe changes before `source_pair` approval; never retune from pilot holdout
scores. Approval fingerprints include both expanded source-stage specs and their language curation.
Later-phase winner/runner-up TOMLs still encode the previous candidate pair; migrate only after review.
The explicit interaction continuation spec is `runs/publication/interaction_patience20.toml`: patience
20, original 120-epoch ceiling and LR schedule (160 was explicitly rejected).
The separate `interaction_metadata.toml` grid uses fresh COD+age+sex runs, original patience 10, COD-only
grouping, and isolated `publication-v1-metadata.parquet` / `screen-metadata/` paths. Before submitting,
run `invoke publication.audit-metadata-pairing --reference <original-run/publication> --profile h100 --lucas`;
require `matched` against checksum-verified original manifests. This manual preflight exits 2 on partition
mismatch; it does not certify augmented datasets or grant scientific approval. Preserve the existing
first-constituent age/sex inheritance for synthetic records in this comparison. Never resume a finished
COD-only checkpoint with metadata input or silently migrate this grid to patience 20.
Metadata COD augmentation preserves edge whitespace between passes to match COD-only perturbations;
`metadata_cod_perturbation_version` invalidates older metadata prepared caches without changing COD-only keys.
The separately requested metadata continuation is `runs/publication/interaction_metadata_patience20.toml`
(2026-10-13): all eight completed COD+age+sex parents from `29599429`, patience 20, unchanged 120-epoch
ceiling and original LR schedule. Use the same prepare-continuation/build/submit workflow and safeguards
as the COD-only continuation, with isolated `interaction-metadata-patience20/` children and fresh W&B IDs.
Keep `interaction_metadata.toml` at patience 10 and preserve both completed COD-only campaigns.
For the explicit COD-only continuation, all eight parents must
finish before `invoke publication.prepare-continuation --config <path> --profile h100 --lucas` passes.
Preparation is dry-run unless `--yes`; it independently copies and hashes parent best checkpoints,
freezes lineage in child `continuation.json`, and allocates fresh W&B IDs without submitting jobs.
Run the documented `hpc.build` and `hpc.submit` steps afterward. Never overwrite parent contracts,
predictions, completion markers, or W&B history, and never use hardlinks for mutable checkpoint copies.
Only patience may differ from the frozen parent recipe. New continuation Config/env fields identify
the source run/state/W&B path and original schedule; they are operational and excluded from legacy
recipe digests, while the fingerprinted lineage guards them separately. Continuation runtime locks
prevent duplicate writers; its early-stopping counter survives allocation resumptions, and paused
allocations retain latest plus best checkpoints. Final restored-model metrics use `selected/val/*`,
separate from `val/*` training curves. The original campaign and later-phase TOMLs remain unchanged.
Continuation scheduler logs and W&B staging live on work3. `hpc/env.sh`, generated jobs, and task
runtime defaults set `WANDB_DATA_DIR` under the managed W&B cache to avoid home-quota staging failures.
Reviewed aggregate audit snapshots live under `docs/publication/reference/`; `data_audit.json` is the
2026-09-06 HPC snapshot and `audits.md` records factual counts. Unresolved choices belong in
`docs/publication/publication_decisions.md`.
Do not mix data-audit observations into the training-results-only `publication_progress.md`, or treat
aggregate source counts as evidence of actual split coverage or cross-lingual eligibility.
The completed Phase 0c snapshots are `docs/publication/reference/split_audit.json` and `split_audit.md`;
preserve their bytes. `reference/audits.md` summarizes the evidence without adding recommendations.
Passing original-split integrity does not certify adequate transfer support or that augmented caches exist.
Before Phase 1a, `uv run --no-sync invoke publication.audit-splits --config
runs/publication/interaction_confirmation.toml --profile h100 --lucas` audits its shared original
partition without training or generating augmented datasets. Profile/user flags mirror training's raw
and processed-data paths; they do not allocate a GPU. Outputs are private
`logs/publication/split_audit.json` and `.md`. Integrity failures return exit code 2; otherwise the report
remains `review_required`, never automatic scientific approval. `--sweep-index` selects one cell if a
different spec contains incompatible original partitions. Keep training and auditing on the shared
`DataHandler.prepare_original_splits` path. Display-only `Config.publication_audit_top_groups` /
`CODLLM_PUBLICATION_AUDIT_TOP_GROUPS` must not change prepared split identity or the frozen training-recipe
digest. The audit reports planned
code/language support from original history plus the unaugmented pretraining masterlist; it rejects
cross-source synthesis, mixed within-source synthesis languages, and masterlist injection rather than
assuming their augmented exposure is unchanged. It does not audit augmented lexical overlaps.

Experiment commands `publication-evaluate` and `publication-baseline` dispatch to
`python -m codllm.evaluation`; `hpc.build` validates frozen evaluation inputs or prepares baseline splits.
These are single-allocation jobs, not duration-based auto-resume campaigns. `hpc.submit` captures explicitly
exported `CODLLM_EVALUATION_CHECKPOINT`, `CODLLM_EVALUATION_REFERENCE_DIR`, and `CODLLM_EVALUATION_DATA_PATH`
into generated job environments. Frozen evaluation needs the matching original run's private `publication/`
directory; never reconstruct a fresh split or train again merely to evaluate an existing checkpoint.

# Application overview

codLLM trains and evaluates transformer models for mapping historical free-text causes of death to ICD10h labels.
The production runtime is the Python package under `src/codllm`, with explicit entrypoints for training
(`python -m codllm.training`) and inference (`python -m codllm.inference`). Runtime behavior is configured through the
`Config` dataclass in `src/codllm/settings/schema.py` and environment overrides parsed by
`src/codllm/settings/env.py`. The core pipeline loads raw historical datasets, harmonizes input fields, preprocesses and
balances data, optionally pretrains on the ICD10h masterlist, fine-tunes Hugging Face models, records metadata, and
writes run-scoped outputs.

Experiment orchestration is handled separately from model code. Human-editable experiment specs live under
`runs/**/*.toml`, LSF resource profiles live in `hpc/lsf_profiles.toml`, and `tasks.py` exposes the
supported workflow through `uv run invoke ...`. Generated LSF scripts and per-run env files are written under
`jobs/generated/` and logs under `logs/` are intentionally ignored by git. Prefer adding or editing TOML specs and LSF
profiles over adding new handwritten shell scripts in `jobs/`. Do not ignore the whole `runs/` tree; only generated
run output directories such as `runs/run-*/` and `runs/*/run-*/` should be ignored so new TOML specs remain addable.
In TOML specs, relative `CODLLM_OUTPUT_DIR` values are resolved below the selected profile/user's `$RUN_STORAGE_DIR`;
prefer this for isolated resumable run roots instead of hardcoded DTU account paths.
Processed raw-data caches live under `Config.data_processed_dir`; prepared split caches live beside the processed file
under `<processed-stem>.splits/<cache-key>/` and include split-time transformations such as multi-COD synthesis,
balancing, hold-out sampling, configured train-source exclusions, and masterlist injection. Keep cache-key metadata in
sync with any option that changes prepared split content.
For reduced-data studies, `Config.dataset_sample_seed` and `CODLLM_DATASET_SAMPLE_SEED` control cohort subsampling
independently of `Config.data_seed` and `CODLLM_DATA_SEED`. When unset, the cohort-sampling seed inherits the resolved
data seed for backward compatibility. Pin the sample seed while varying the data seed to compare split/preparation
variability on one fixed sampled cohort.
Publication evaluation settings belong to `Config` and `config_from_env`: `evaluation_protocol=row|cod`,
`publication_eval_enabled`, language inventory/override paths, missing-COD policy, `prediction_export_enabled`,
and `train_sample_fraction`. `CODLLM_PROCESSED_FILENAME` selects a versioned processed filename. Include all
split-changing settings and language-curation content digests in prepared-cache identity. Keep
`DataSplits.original_train` before augmentation, and preserve raw `cod_text`, stable `row_uid`, source/record
identities, and reviewed language metadata through processing, split caching, and tokenization metadata;
do not pass provenance columns into model tensors. Synthetic rows must retain all original constituent UIDs.
Use conservative full-COD NFC/case/whitespace grouping, globally across sources and linked records.

Reviewed language metadata is `data/curation/source_languages.toml`; Belgium is Flemish/Belgian Dutch (`nl`)
following the dataset owner's clarification, as is Amsterdam. Source transfer is not language transfer.
New `pub_v1_*` metrics use original historical exposure and a separate all-adaptation exposure inventory;
unknown/mixed language invalidates strict absence claims. Keep legacy metric semantics unchanged.
Private content-addressed prediction exports and frozen text-bearing manifests live below each run's
`publication/` directory, not in source control or automatic W&B artifacts. Preserve these for recovery;
new scalar reporting must not depend on successful W&B synchronization. Tests must use synthetic CPU
fixtures/local random models, not download pretrained models or require access to private archives.
Repository maintenance helpers live under `src/codllm/maintenance/` and are exposed via `invoke maintenance.*` tasks.
Keep dataset cache cleanup config-driven and dry-run by default; do not delete raw data as part of maintenance cache
clearing. Broad cache cleanup may delete processed-data caches, prepared split caches, local run/checkpoint directories,
generated LSF submissions, logs, Python/tool caches, managed HPC runtime roots under `$RUN_STORAGE_DIR`, and explicit
runtime caches such as Hugging Face, torch, W&B, and uv cache paths. It must not delete source code, checked-in TOML
specs, raw datasets, arbitrary files under `models/`, or generic profile cache roots that are not clearly owned by
codLLM.
Maintenance tasks that inspect or clear generated storage should use the currently sourced HPC storage environment, or
`--lucas`/`--user lucas` when inspecting Lucas's `/work3/s234805` storage from a shell where the env is not set. On DTU
HPC, status output labels shared filesystem capacity as `filesystem_*` and reports user quota separately when the DTU
quota scripts are installed; do not interpret shared filesystem totals as available user quota.
Generated TOML sweep runs export `CODLLM_EXPERIMENT_SWEEP_ID=codllm-<experiment-name-slug>` and
`WANDB_RUN_GROUP=<experiment-name>`. Do not auto-generate `WANDB_SWEEP_ID`; W&B treats it as a native sweep id and fails
unless that sweep exists. Only set `WANDB_SWEEP_ID` explicitly in `[env]` when attaching to a real W&B sweep.
New runs default to the W&B project `codllmdev/codllm` through `WandbConfig`; use the
`CODLLM_WANDB_ENTITY` and `CODLLM_WANDB_PROJECT` environment variables only for deliberate per-run overrides.
Resumable LSF training persists `wandb_run_id.txt` in the stable `CODLLM_RUN_STATE_DIR`, not a scheduler-slot-specific
checkpoint path; retain the checkpoint-local read fallback for older runs. Publication specs should set
`CODLLM_WANDB_MODE=online` explicitly. When `.resume_needed` is present, the Transformers W&B train-end hook must skip
the intermediate final-model artifact so checkpoint save, telemetry flush, and resubmission fit inside the wall-time
safety margin.
Native W&B samples do not automatically become codLLM settings. Use the allowlisted wrapper in
`src/codllm/experiments/bayesian.py`, keep agent trials single-slot, and isolate every trial's output root.
Use `[sweep]` for Cartesian environment-variable dimensions. Use `[[variants]]` for lockstep dimensions such as
model/profile pairs; each variant may set `base = "../profiles/..."` and optional `[variants.env]`, and variants cross
with `[sweep]` without crossing with one another.
Training runs log compact W&B data visualizations under `data/*`, and evaluation error tables under
`<scope>/errors/*`, where scopes include `val`, `test`, final full `holdout/full` plus legacy `holdout`, sampled
`holdout/sample` plus legacy `holdout/val`, and pretraining scopes. Keep final leave-one-source-out metrics visible
under both `holdout/full/*` and compatibility `holdout/*` so W&B runs visibly contain both `val/*` and hold-out metrics.
Error tables aggregate ICD10h labels to the chapter-block prefix, i.e. the first three characters of each code.
Prepared split cache metadata includes training balance diagnostics used by these visualizations; keep those diagnostics
cache-safe and summary-only rather than adding visualization-only columns to training dataframes.
H100 profiles request 17 CPU cores so H100 runtime specs can use 16 DataLoader workers plus the main process.

On HPC systems, source `hpc/env.sh` before any `uv` command. This puts `UV_CACHE_DIR`, `UV_PROJECT_ENVIRONMENT`,
`UV_PYTHON_INSTALL_DIR`, Hugging Face caches, torch caches, and W&B caches under the configured storage unit instead of
personal user space. After syncing once, prefer `uv run --no-sync invoke ...` for plan/submit commands to avoid
unexpected dependency downloads.

# Code style

* Follow existing code style.
* Keep line length within 120 characters.
* Optional seq2seq hierarchy training uses `CODLLM_ICD10H_DECODER_MODE=hierarchy` and an optional four-number
  `CODLLM_ICD10H_DEPTH_WEIGHTS` JSON array. Use a fresh output root and disable legacy uncertainty scoring for
  constrained runs. `legal_text` is an inference/frozen-evaluation control for ordinary checkpoints. Preserve
  decoder metadata, tokenizer files and weights together when moving or resuming a hierarchy checkpoint.
* Use f-strings for formatting.
* Use type hints
* Do not add inline comments unless absolutely necessary.
* Keep implementations config-first and consistency-first:
  * User-editable defaults must be defined in `Config` (inside the class), not as
    module-level constants.
  * Reuse existing config fields and shared helpers (for example `_default_device`,
    `resolved_max_target_length`, and existing path/metadata resolvers) instead of
    duplicating logic.
  * Do not hardcode defaults in multiple places when the same value already exists in
    `Config`; wire code to `Config` so behavior updates dynamically when config changes.
  * When adding runtime options, add them to `Config` and `config_from_env`, and ensure
    all relevant call sites and tests use the config-driven value.
  * Label harmonization is standard processed-data behavior controlled by `Config.label_harmonization_enabled`,
    `Config.label_harmonization_masterlist_path`, `Config.label_harmonization_masterlist_sheet_name`,
    `Config.label_harmonization_transfer_sheet_name`, and the matching `CODLLM_LABEL_HARMONIZATION_*` env vars. Do not
    use `pretrain_*` settings for processed-data harmonization or classifier label vocabulary.
  * Label standardization is a tracked curation overlay, not a raw-data edit or a processed-cache patch. Use
    `data/curation/label_standardization.toml` for reviewed dataset-level rules and
    `data/curation/label_standardization_overrides.csv` for exact row-level exceptions. Runtime behavior is controlled
    by `Config.label_standardization_enabled`, `Config.label_standardization_rules_path`,
    `Config.label_standardization_overrides_path`, and the matching `CODLLM_LABEL_STANDARDIZATION_*` env vars. Keep
    these overlay files in processed-data cache metadata so curation edits trigger rebuilds.
  * Pretraining warmup is controlled independently by `Config.pretrain_warmup_ratio` and
    `CODLLM_PRETRAIN_WARMUP_RATIO`; do not reuse fine-tuning `warmup_ratio` for pretraining.
  * Pretraining early stopping and best-checkpoint reloading are independently controlled by
    `Config.pretrain_early_stopping_patience`, `Config.pretrain_load_best_model_at_end`,
    `CODLLM_PRETRAIN_EARLY_STOPPING_PATIENCE`, and `CODLLM_PRETRAIN_LOAD_BEST_MODEL_AT_END`. When unset, these inherit
    their fine-tuning counterparts.
  * Final test and test-based uncertainty evaluation can be suppressed during tuning with
    `Config.final_test_eval_enabled` and `CODLLM_FINAL_TEST_EVAL_ENABLED`; this must not change split construction.
  * Synthetic multi-COD rows for masterlist pretraining are controlled independently by
    `Config.pretrain_multicod_synthetic_ratio`, `Config.pretrain_multicod_synthetic_text_separators`,
    `CODLLM_PRETRAIN_MULTICOD_SYNTHETIC_RATIO`, and `CODLLM_PRETRAIN_MULTICOD_SYNTHETIC_TEXT_SEPARATORS`; do not reuse
    fine-tuning `multicod_*` settings for pretraining. Separator env vars are JSON string arrays and preserve
    whitespace.
  * Processed input field prefixes are owned by `Config.input_field_prefixes`; do not hardcode
    `cod: `, `age: `, or `sex: ` when building or parsing processed text.
  * The default training input is COD text only. Set `Config.training_input` or `CODLLM_TRAINING_INPUT` explicitly for
    runs that should include age, sex, or other supported fields.
  * Floor-upsample copy perturbation count is controlled by `Config.balance_perturbation_mean`,
    `Config.balance_perturbation_variance`, `Config.balance_perturbation_loft`,
    `CODLLM_BALANCE_PERTURBATION_MEAN`, `CODLLM_BALANCE_PERTURBATION_VARIANCE`, and
    `CODLLM_BALANCE_PERTURBATION_LOFT`. Whole-training-set base perturbation is controlled separately by
    `Config.base_perturbation_rate`, `Config.base_perturbations`, `Config.base_perturbation_mean`,
    `Config.base_perturbation_variance`, `Config.base_perturbation_loft`, `CODLLM_BASE_PERTURBATION_RATE`,
    `CODLLM_BASE_PERTURBATIONS`, `CODLLM_BASE_PERTURBATION_MEAN`, `CODLLM_BASE_PERTURBATION_VARIANCE`, and
    `CODLLM_BASE_PERTURBATION_LOFT`. These values scale by the length of the processed `cod` text segment; loft caps
    the stochastic variance tail at mean plus loft standard deviations. Do not reintroduce a fixed
    perturbations-per-sample control for training rows.
  * Multi-COD dataset behavior is part of split preparation. Use the existing `multicod_*` config fields for
    label-order shuffling and training-only synthetic single-COD merges, and keep cross-source synthetic merging opt-in
    rather than the default. Use `Config.multicod_synthetic_text_separators` and
    `CODLLM_MULTICOD_SYNTHETIC_TEXT_SEPARATORS` for stochastic synthetic COD text separators; the env var is a JSON
    string array and preserves whitespace.
  * Dataset leave-one-source-out evaluation is controlled by `Config.hold_out_dataset` and
    `CODLLM_HOLD_OUT_DATASET`. Hold-out matching uses processed `source_id` values, removes the entire matching source
    from train/val/test splitting, keeps normal val/test splits on the remaining sources, and evaluates the held-out
    rows after training with `holdout_full_*` metrics that are logged as `holdout/full/*` plus legacy `holdout/*`
    aliases. `Config.train_excluded_source_ids` and `CODLLM_TRAIN_EXCLUDED_SOURCE_IDS` remove non-training reference
    sources from the remaining pool before sampling/splitting; hold-out sweeps should exclude
    `historic_strings_en_2024` unless deliberately measuring with that reference source in training. During-training
    sampled hold-out evaluation is controlled separately by `Config.hold_out_evaluate_per`,
    `Config.hold_out_evaluate_ratio`, `CODLLM_HOLD_OUT_EVALUATE_PER`, and `CODLLM_HOLD_OUT_EVALUATE_RATIO`, and logs
    as `holdout/sample/*` plus legacy `holdout/val/*`; the final post-training hold-out evaluation must always use the
    full held-out source.
  * `CODLLM_SAVE_STRATEGY_BEST_METRIC` supports single-label metrics plus multi-COD metrics such as `exact_match`,
    `sample_f1`, `sample_jaccard`, `micro_jaccard`, `hamming_loss`, and `hamming_score`; source-transfer metrics such
    as `source_transfer_label_accuracy`, `source_transfer_label_macro_f1`, and `source_transfer_label_recall` are also
    valid save metrics.
  * W&B run-page config volume is controlled by `Config.wandb.run_config_mode` and
    `CODLLM_WANDB_RUN_CONFIG_MODE=minimal|standard|full`; scalar metric volume is controlled by
    `Config.wandb.metric_mode` and `CODLLM_WANDB_METRIC_MODE=core|standard|all`. Keep full reproducibility payloads in
    W&B artifacts instead of flattening every metadata field onto the run page by default.
* Ensure new or updated tests are compatible with GitHub Actions (CPU-only Linux runners
  by default) and do not depend on local-only resources or hardware.

# Documentation

* Licensing is scoped in `docs/licensing.md`: software/configuration/code examples use Apache-2.0 (`LICENSE`),
  while project-authored prose, thesis contributions, and released model contributions use CC BY 4.0
  (`LICENSES/CC-BY-4.0.txt`). Preserve `NOTICE`, legacy MIT notices, and all upstream model/data terms.
  Never apply the project licenses to third-party archival data or masterlists. Keep `CITATION.cff`, package metadata,
  repository documentation, and Hugging Face cards/notices consistent when changing release terms. A research citation
  is requested, not an additional license condition; do not describe standard licenses as requiring citation for all use
  or claim that newer terms revoke prior MIT/Apache grants. Model releases must include their upstream license notices.

* Project documentation lives under `docs/`, with publication plans, submission commands, and results under
  `docs/publication/`. Keep the root `README.md` as a short navigation entrypoint and retain `AGENTS.md` at the
  repository root for agent discovery. Run and experiment directory READMEs stay beside the files they describe.
* Keep `docs/publication/` to its index, `publication_plan.md`, `publication_progress.md`,
  `publication_results.md`, `publication_decisions.md`, `publication_presentation.md`, and `publication_ideas.md`.
  Use the ideas file as a working record of exploratory progress, results, and decisions about publication.
  Keep implementation plans separate under `docs/superpowers/plans/`.
  The presentation file is a figure reference only, not a slide deck, outline, or script. Keep validation and
  dataset-holdout figures clearly labelled; never relabel validation as test results.
  Results summarizes observed phase-by-phase
  comparisons with figures generated by `reference/figures/create.py`; keep explanations brief.
  Put detailed result tables, immutable audit snapshots, aggregate scalar inputs,
  and commands under `reference/`. Update these existing documents instead of creating a narrative per campaign.
  Progress records factual status and scores; the plan records agreed study design; decisions distinguish
  confirmed choices from pending ones. Do not add speculative interpretations, recommendations, or research
  ideas unless Lucas supplies or explicitly requests them. Avoid duplicated prose, old launch walkthroughs,
  and cleanup/quota logs. Preserve numerical evidence and original audit bytes when reorganizing.
* The revised publication plan separates row, grouped-COD, source-held-out, and external evaluation.
  Selected-checkpoint consistency reporting uses ten completed epochs B-9 through B, anchored to the
  actual macro-F1-selected checkpoint for every metric, not the last ten epochs before stopping.
  Follow publication_plan.md's Checkpoint consistency section: exclude restored-best reevaluations, label inherited parent
  windows, never splice replayed trajectories, and report missing histories rather than filling them.
  This exploratory diagnostic does not change selection rules or estimate seed uncertainty.
  Reproduce the reviewed aggregate ledger with `uv run --no-sync python -m experiments.checkpoint_consistency
  --input docs/publication/reference/checkpoint_consistency_input.json
  --output-json logs/publication/checkpoint_consistency.json
  --output-md logs/publication/checkpoint_consistency.md`; CPU tests are `tests/test_checkpoint_consistency.py`.
  This calculator is offline and consumes curated scalar histories, not private row-level predictions.
  Regenerate publication figure examples with `uv run --no-sync python
  docs/publication/reference/figures/create.py`. Keep PNG/SVG examples beside that script and captions in
  `reference/results.md`; use the reviewed aggregate ledgers, not copied score tables or live private data.
  Treat existing publication TOMLs as the previous campaign until explicitly migrated; documentation of a planned
  protocol or metric does not establish runtime support. Preserve legacy metric semantics and curve provenance.
  Presentation holdout uncertainty curves use `uv run --no-sync python -m experiments.publication_holdout_uncertainty
  --output <private-HPC-analysis-directory>` on an interactive GPU node, with `hpc/env.sh` sourced first.
  This verifies enhanced pilot artifacts, calibrates on frozen validation, and scores the actual held-out archives;
  it does not reconstruct splits or train models. Reuse `codllm.uncertainty.end_of_training`, its temperature fit,
  scorer, and coverage-ranking helper; do not implement a separate uncertainty estimator. Since 2026-10-25,
  the fitted validation temperature is applied to scoring logits; greedy decoding is unchanged. Earlier artifacts
  saved temperature but used unscaled scores. Keep per-record outputs on HPC; copy only `holdout_uncertainty.json`
  to `docs/publication/reference/`. Plot block micro F1 for enhanced models only, retaining original row weights
  and the existing stable-tie ranking. These are descriptive holdout curves, not confidence intervals.
  Belgium's Dutch is present via Amsterdam; Danish is absent from the Copenhagen fold's task-adaptation inventory.
  Do not claim absent multilingual-backbone exposure. Reuse `reference/figures/create.py` for figures.
  Existing `source_transfer_label_*` metrics index sources, not languages; do not describe them as verified
  cross-lingual transfer without a separate language/exposure audit.
* The baseline temperature fit now uses all eligible validation rows by default. An explicit
  `CODLLM_UNCERTAINTY_TEMPERATURE_MAX_RECORDS` uses seeded source-stratified sampling. Keep raw uncertainty
  artifacts private. The October figures retain their original source snapshot and calibration.
* For the matched correctness comparison, use `uv run --no-sync python -m experiments.publication_correctness
  --stage score --batch-size 32 --output <private-root>` on a GPU, then the same command with `--stage compare`
  on CPU using the same source snapshot. Outputs include a private estimator and an aggregate comparison per archive.
  Point `CODLLM_CORRECTNESS_MODEL_PATH` or the inference flag `--correctness-model` at a trusted fitted bundle.
  Use the matching frozen checkpoint and decoding settings. The score is a probability for the raw emitted code set.
* Use existing docstring style.
* Ensure all functions and classes have docstrings.
* Use Google style for docstrings.
* Ensure new or updated tests are compatible with GitHub Actions (CPU-only Linux runners by default) and do not
  depend on local-only resources or hardware.
* Update this `AGENTS.md` file whenever a change affects how future agents should work in this repo. This includes:
  * adding, removing, or changing project commands, dependencies, task names, test commands, lint commands, or HPC
    submission workflows;
  * changing configuration ownership rules, environment variable behavior, experiment spec formats, generated file
    locations, or required local/HPC setup;
  * introducing new conventions for code style, documentation, tests, data handling, generated artifacts, or secrets;
  * adding a tool or workflow that future agents should prefer over an older path.
* Do not update `AGENTS.md` for ordinary feature code, bug fixes, or tests when the existing commands and conventions
  remain accurate.
