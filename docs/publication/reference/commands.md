# Publication commands

Run from the repository root. [Plan](../publication_plan.md) and [decisions](../publication_decisions.md)
define the stage to run; the table below is not an instruction to submit every stage.

## HPC setup

```shell
cd ~/codLLM
source hpc/env.sh
uv sync
```

Sync after dependency changes; otherwise use `uv run --no-sync`. From the laptop,
`uv run connect --lucas` opens the shared connection; `--status` checks it.

## Phase 2: plain versus selected

Ten fresh training runs, split into two submissions. Lucas approved the four pilots on 2026-10-20:
`source_comparison_selected.toml` uses floor 0, synthesis .30, pretraining 48, COD-only, patience 20,
max 120 and the original cosine schedule. Lucas requested the remaining six jobs on 2026-10-28 with unchanged settings.
`source_comparison_plain.toml` disables the enhancements while inheriting the same shared policy.
These are recipe definitions, not two extra jobs. Recipe edits require renewed review and approval.

### Phase 2a: Copenhagen and Belgium — four jobs

Submitted on 2026-10-20 as `29760677[1-4]`. The commands below record the launch procedure;
do not submit another copy while these jobs are active.

```shell
uv run --no-sync invoke experiments.plan --config runs/publication/source_transfer_pilot.toml
uv run --no-sync invoke hpc.build --config runs/publication/source_transfer_pilot.toml --profile h100 --lucas
uv run --no-sync invoke hpc.submit --config runs/publication/source_transfer_pilot.toml --profile h100 --lucas --duration 1w --dry-run
uv run --no-sync invoke hpc.submit --config runs/publication/source_transfer_pilot.toml --profile h100 --lucas --duration 1w
```

### Phase 2b: Amsterdam, Madrid, and Ipswich — six jobs

Submitted at Lucas's request on 2026-10-28 (Europe/Athens) as `29834986[1-6]` to `gpuh100` after all six
data-cache builds passed. Indices: enhanced/plain Amsterdam `[1–2]`, Madrid `[3–4]`, Ipswich `[5–6]`.
The launch uses the unchanged pilot settings and the existing one-week auto-resume policy. Do not resubmit
while these jobs or their automatic continuations are active.
HPC submission directory: `jobs/generated/publication_v1_source_comparison_remaining-20261027-234805-036912/`;
its timestamp uses the HPC timezone. Build/submission logs are under `logs/publication/phase2b-20261028/`.

After checking pilot execution and original-partition pairing, keep the recipes unchanged.
Do not select or retune them using pilot holdout scores.

```shell
uv run --no-sync invoke experiments.plan --config runs/publication/source_transfer_validation.toml
uv run --no-sync invoke hpc.build --config runs/publication/source_transfer_validation.toml --profile h100 --lucas
uv run --no-sync invoke hpc.submit --config runs/publication/source_transfer_validation.toml --profile h100 --lucas --duration 1w --dry-run
uv run --no-sync invoke hpc.submit --config runs/publication/source_transfer_validation.toml --profile h100 --lucas --duration 1w
```

W&B groups: `publication_v1_source_comparison_pilot` and `publication_v1_source_comparison_remaining`.
Each archive has `selected-<archive>` and `plain-<archive>` variants. Outputs use the new
`$RUN_STORAGE_DIR/checkpoints/publication-v1/source-comparison/{selected,plain}/<archive>/` roots.
Neither arm resumes Phase 1 weights. Preserve original manifests and selected holdout prediction exports.

## Build and submit another stage

After the required decision and approval, choose one specification from the table:

```shell
PUBLICATION_SPEC=runs/publication/row_split_confirmation.toml
uv run --no-sync invoke hpc.build --config "$PUBLICATION_SPEC" --profile h100 --lucas
uv run --no-sync invoke hpc.submit --config "$PUBLICATION_SPEC" --profile h100 --lucas --duration 1w --dry-run
uv run --no-sync invoke hpc.submit --config "$PUBLICATION_SPEC" --profile h100 --lucas --duration 1w
```

Training uses one-week resumable campaigns. **Omit `--duration 1w` for baselines and frozen evaluation**;
they use single allocations. Output roots are defined in the TOMLs under `$RUN_STORAGE_DIR`.
Use new roots when changing a completed recipe.

All specification paths below are relative to `runs/publication/`.

| Phase | Specification | Cells | Approval |
|---|---|---:|---|
| 2a plain / selected pilots | `source_transfer_pilot.toml` | 4 | `source_pair` |
| 2b plain / selected remaining folds | `source_transfer_validation.toml` | 6 | `source_pair` |
| 3 row comparison | `row_split_confirmation.toml` | 1 | `recipe` |
| 3 source ablations | `source_ablation_controls.toml` | 4 | `recipe` |
| 3 baselines | `baselines_grouped.toml`, `baselines_row.toml`, `baselines_copenhagen.toml`, `baselines_belgium.toml` | 3 each | `recipe` |
| 4 calibration | `reduced_data_calibration.toml` | 4 | `recipe` |
| 4 split seeds | `reduced_split_sensitivity.toml` | 8 | `reduced` |
| 4 training seeds | `reduced_training_seed_sensitivity.toml` | 4 | `reduced` |
| Optional metadata / perturbation | `metadata_confirmation.toml`, `perturbation_confirmation.toml` | 3 each | `recipe` |
| Optional large / XL | `model_scale_confirmation.toml`, `model_scale_xl.toml` | 2 / 1 | `recipe` |
| Optional scale source folds | `scale_source_confirmation.toml` | 2 | `recipe` |
| 6 internal / external | `frozen_test_evaluation.toml`, `external_evaluation.toml` | 1 each | `final` |
| 6 final baselines | `baselines_final.toml` | 3 | `final` |
| Optional fresh final training | `final_model.toml` | 1 | `final` |

Completed specifications: `smoke.toml`, `interaction_confirmation.toml`, `interaction_patience20.toml`,
`interaction_metadata.toml`, and `interaction_metadata_patience20.toml`. Preserve their outputs; do not resubmit.
`screening_controls.toml` defines two Phase 1 controls; no separate completion record is in the current ledger.

Later-phase candidate settings belong in `candidate_winner.toml` and `candidate_runner_up.toml`.
These still encode the previous pair; review/migrate later phases after the new Phase 2 comparison.
Phase 2 shared overrides belong in `source_comparison_selected.toml`; the plain recipe inherits them.
The reduced fraction belongs in `reduced_protocol.toml`; sample seed stays 777.
Scale source confirmation defaults to large. Selecting XL requires matching profile, accumulation,
and new output roots. Later stopping/input policies require review before submission.

## Record an approved decision

Only after Lucas has made the decision:

```shell
read -r -p "Decision and supporting run IDs: " PUBLICATION_REVIEW_NOTE
uv run --no-sync invoke publication.approve --stage source_pair --note "$PUBLICATION_REVIEW_NOTE"
```

Use `source_pair` before Phase 2, `recipe` after the paired source panel, `reduced` after cohort calibration,
and `final` after freezing assessment. Candidate, Phase 2 comparison/launch recipe, language-curation,
or reduced-protocol edits invalidate affected approvals. Mirror the actual choice in
[decisions](../publication_decisions.md).

## Frozen evaluation

Use a selected fine-tuning checkpoint and its matching original `publication/` directory:

```shell
read -r -p "Absolute selected checkpoint directory: " CODLLM_EVALUATION_CHECKPOINT
read -r -p "Absolute original run publication directory: " CODLLM_EVALUATION_REFERENCE_DIR
export CODLLM_EVALUATION_CHECKPOINT CODLLM_EVALUATION_REFERENCE_DIR
unset CODLLM_EVALUATION_DATA_PATH
PUBLICATION_SPEC=runs/publication/frozen_test_evaluation.toml
uv run --no-sync invoke hpc.build --config "$PUBLICATION_SPEC" --profile h100 --lucas
uv run --no-sync invoke hpc.submit --config "$PUBLICATION_SPEC" --profile h100 --lucas
```

For external assessment, also export `CODLLM_EVALUATION_DATA_PATH` to the curated CSV/Parquet and use
`external_evaluation.toml`. Required columns: `source_id`, `record_id`, `text`, `label`;
optional `cod_text` retains the original description. Text must match the model's input format,
and labels use full ICD10h codes. Freeze reviewed language metadata before final approval.
External data and label mapping are not supplied by the specification.

Use `baselines_final.toml` for the prespecified final baseline fits. Rebuilding a split or retraining
the transformer is not required for frozen evaluation. Calibration uses the original validation split.

## Recover selected results

```shell
uv run --no-sync invoke publication.report --root "$RUN_STORAGE_DIR/checkpoints/publication-v1"
```

Output: `logs/publication/selected_results.csv`. Verify completion markers, checkpoint identity,
and prediction exports before updating [progress](../publication_progress.md).
Private predictions and text-bearing manifests stay under the run's `publication/` directory.

For aligned prediction files, `publication.bootstrap --first <parquet> --second <parquet>` computes
paired COD/linked-record bootstrap intervals for pooled macro F1, micro F1, equal-source reference macro
F1, exact match, sample F1, and block micro F1. Defaults: 10,000 Bayesian draws, seed 777.
Use `--weighting multinomial` for ordinary resampling. Bayesian output is a 95% equal-tail Bayesian
interval; multinomial output is a nominal percentile confidence interval. Neither includes training-seed
variance, validation-selection bias, or uncertainty over new archives.

### Completed Phase 2 pilots

The 2026-10-25 recovery verified all four original partitions, selected validation and full-holdout
prediction digests, checkpoint identities, completion markers, and the matched training policy.
It analyzed the two archive pairs with 10,000 Bayesian and 10,000 ordinary group-bootstrap draws.
The [aggregate ledger](source_transfer_pilot_results.json) and [score CSV](source_transfer_pilot_scores.csv)
contain portable evidence; private predictions, manifests, and cached draws remain on HPC.

The exact recovery scripts and isolated source copy are retained under
`$RUN_STORAGE_DIR/analysis/phase2-20261025/source/`. From an interactive A100 shell with `hpc/env.sh` sourced:

```shell
phase2_source="$RUN_STORAGE_DIR/analysis/phase2-20261025/source"
export PYTHONPATH="$phase2_source/src:$phase2_source"
uv run --no-sync python "$phase2_source/recovery/recover.py"
uv run --no-sync python "$phase2_source/recovery/enrich.py"
```

Output: `$RUN_STORAGE_DIR/analysis/phase2-20261025/results.json`; cached draws are checked against
prediction/configuration/implementation fingerprints. This recovery reads completed runs and performs
no training or model evaluation. Exit the A100 shell afterward and verify that the allocation ended.
The original analysis job `29811901` was verified `DONE` and its SSH client closed on 25 October.

### Calibrated holdout uncertainty curves

The presentation uncertainty analysis uses only the two completed enhanced checkpoints and their actual frozen
Belgium/Copenhagen holdouts. It verifies checkpoint weights, contract and prediction checksums, original row
identities and record links, and the separation of the held-out source from training and validation. The frozen
validation manifest supplies calibration data; it is never reconstructed and holdout labels do not fit temperature.

The archived October implementation fitted temperature on the first 2,000 validation rows and applied it to token
logits before computing its five uncertainty signals. This application step was fixed on 25 October 2026;
older pipeline artifacts saved a fit but used unscaled scores. Greedy generation is unchanged. Existing
`compute_rc_curve_by_coverage` sorting and floor-count semantics are retained, sampled at 1% rejection increments.
Block micro F1 uses the publication metric after three-character code collapse; no new uncertainty estimator is used.

To reproduce the October result, use its archived source snapshot and a fresh output directory from an
interactive GPU allocation after sourcing `hpc/env.sh`.

```shell
uv run --no-sync python -m experiments.publication_holdout_uncertainty \
  --evidence docs/publication/reference/source_transfer_pilot_results.json \
  --output "$RUN_STORAGE_DIR/analysis/holdout-uncertainty-october-reproduction"
```

The 25 October calculation used interactive H100 job `29814643`, verified `DONE`, with its SSH client closed.
An isolated source snapshot containing the
corrected shared pipeline and runner is retained under
`$RUN_STORAGE_DIR/analysis/holdout-uncertainty-calibrated-20261025/source/`; the HPC checkout is unchanged.
`PYTHONPATH` points to that snapshot's `src` directory, and the runner and evidence are invoked by absolute paths
within the snapshot. Each archive's `unique-inputs/temperature.json`, `predictions.jsonl`, and pipeline artifacts
remain private, along with the expanded full-row `holdout_scores.parquet`. Reusing a cache requires matching
input provenance, runner/shared-module hashes, prediction checksum, and fitted-temperature checksum.

Identical processed input strings are scored once by deterministic per-record inference, then expanded to all
original rows before ranking and metrics. Every held-out record retains its original weight. Only the aggregate
`holdout_uncertainty.json` is copied to `docs/publication/reference/`. Regenerate the three presentation PNG/SVG
pairs with `uv run --no-sync python docs/publication/reference/figures/create.py`.

The former unscaled validation/exact-match calculation is superseded. Its aggregate ledger
`validation_uncertainty.json` is retained as history; its exact runner remains under the earlier private HPC
`analysis/validation-uncertainty-20261025/` directory. Its H100 job `29814466` was verified `DONE`.

### Matched whole-code-set correctness comparison

The December experiment reads the two enhanced pilot checkpoints and their frozen original partitions.
Run the scoring command on a GPU and the comparison command on CPU after sourcing `hpc/env.sh`.
Use an experiment-owned output directory and the same batch size for both stages.

```shell
root=/work3/s234805/codllm-node/uncertainty-20261201/final
uv run --no-sync python -m experiments.publication_correctness --stage score --device cuda --batch-size 32 --output "$root"
uv run --no-sync python -m experiments.publication_correctness --stage compare --device cpu --batch-size 32 --output "$root"
```

Each archive receives matched raw decoder scores and mean entropy at two temperatures. One temperature uses
all eligible internal validation records and the other is the original October fit. The private estimator
file is `<private-root>/<archive>/estimator-777`. Its checkpoint and decoding identity are in the adjacent
`scores.json`. `--archive belgium` or `--archive copenhagen` selects one pilot. The two-archive comparison
writes the portable `holdout_correctness.json`. Copy that aggregate to `docs/publication/reference/` to
regenerate the review, archive accuracy and rare-code figures with the existing figure script.

The 1 December run used H100 allocation `30509793` for full scoring and allocation `30510386` for CPU
fitting, 10,000 paired draws and verification. Both ended in `DONE`. The experiment directory above
contains both estimators and per-record predictions under their archive names. The sibling
`source-a6ad55c30a0c` snapshot contains the scoring code and `source-20c2fe7b73a1` the verified code
and command examples. Normal inference reproduced all 32 sampled emissions per archive. The maximum
absolute probability difference was zero on the Belgian GPU replay and 0.00000165 on the Copenhagen
CPU replay against its GPU-scored output.

To score the same review queues at 0%, 10%, …, 100%, run the following command on CPU from the
repository root. It verifies the saved prediction checksums, frozen holdout references, row order
and previously measured error capture.

```shell
root=/work3/s234805/codllm-node/uncertainty-20261201/final
uv run --no-sync python -m experiments.publication_review_f1 --root "$root"
```

The resulting `holdout_review_f1.json` contains aggregate full-code and three-character-block micro F1
for the unreviewed records and for the entire archive after perfect correction. Copy the file to
`docs/publication/reference/` and run the existing figure script to regenerate the PNG and SVG.
DTU job `30513745` used the `review-f1-312ee57cefbd` source snapshot and finished in `DONE`.
Direct replacement at the 10% review budget reproduced both F1 scores for each archive, ranking and code resolution.

### Frontier internal test

The frontier evaluation selects the COD-only patience-20 run with balance floor 0, multi-COD synthesis
0.30 and 48 masterlist pretraining epochs from the frozen Phase 1 ledger. Run the first command on GPU
and the second on CPU, from the repository root with the HPC environment sourced. Use a fresh private
output directory for a new scoring run.

```shell
root=/work3/s234805/codllm-node/frontier-test-20261201/results
uv run --no-sync python -m experiments.publication_frontier_test --output "$root" --stage score
uv run --no-sync python -m experiments.publication_frontier_test --output "$root" --stage report
```

The first stage fits temperature on internal validation and scores the frozen validation and test
manifests. The second fits the correctness detector on validation, verifies the test partition,
and produces `frontier_test.json`. Copy only this aggregate to `docs/publication/reference/` to
regenerate the four frontier figures with the publication figure script.
The 1 December scoring and reporting snapshots are `source-2815748971f8` and `source-ce497d45c17a`
beside the private results directory. H100 job `30514486` and CPU analysis job `30514572` both finished in `DONE`.

### Equal-label F1 and review yield

The CPU analysis reuses the saved predictions, confidence scores and original reference manifests.
It checks each reconstructed ranking against the frozen error-capture curve at all 101 budgets.

```shell
base=/work3/s234805/codllm-node
uv run --no-sync python -m experiments.publication_review_metrics \
  --holdouts "$base/uncertainty-20261201/final" --frontier "$base/frontier-test-20261201/results" \
  --output "$base/review-metrics-20261201/review_metrics.json"
```

Copy `review_metrics.json` to `docs/publication/reference/` and run the existing figure script to
regenerate the label-balanced F1 and incremental review-yield figures.

### Coverage and all Phase 1 comparisons

Use an [interactive A100 shell](../../hpc_connection.md#interactive-a100-analysis) for the following analysis,
with `hpc/env.sh` sourced. This reads frozen original manifests and saved selected validation predictions;
it performs no training or test-set model evaluation.

```shell
uv run --no-sync invoke publication.analyze \
  --root "$RUN_STORAGE_DIR/checkpoints/publication-v1" \
  --output "$RUN_STORAGE_DIR/analysis/publication-20261020/bayesian" \
  --weighting bayesian
uv run --no-sync invoke publication.analyze \
  --root "$RUN_STORAGE_DIR/checkpoints/publication-v1" \
  --output "$RUN_STORAGE_DIR/analysis/publication-20261020/multinomial" \
  --weighting multinomial
```

The campaign comprises 112 within-campaign recipe pairs, 16 matched metadata comparisons, and 16
patience comparisons. Run outputs include `coverage.json`, `bootstrap.json`, `paired_intervals.csv`,
`paired_intervals.md`, and private cached `draws/`. Draw caches are keyed by prediction checksum,
settings, and implementation checksum; a different implementation requires a fresh output directory.
The 2026-10-20 execution used an isolated source copy under the analysis root to preserve unrelated
changes in the active HPC checkout.
To reuse that copy, set `PYTHONPATH="$RUN_STORAGE_DIR/analysis/publication-20261020/source/src"` and
add `--search-root "$RUN_STORAGE_DIR/analysis/publication-20261020/source"` immediately after `invoke`.

Retain original archives and predictions on HPC. The publication reference contains aggregate-only
copies: `label_coverage.json`, `paired_bootstrap.json`, `paired_bootstrap_multinomial.json`,
and the corresponding paired interval tables. The Bayesian weights retain observed rare-label support;
ordinary resamples can omit rare codes. Both reports include fixed-support macro sensitivity metrics.
See [paired methods and intervals](paired_intervals.md) and
[ordinary-bootstrap sensitivity](paired_intervals_multinomial.md). These are exploratory, individual
intervals without multiplicity adjustment. Exit the A100 shell
after the analysis and verify that the interactive LSF job ended.

## Checkpoint consistency

Run locally; no HPC or training is needed:

```shell
uv run --no-sync python -m experiments.checkpoint_consistency \
  --input docs/publication/reference/checkpoint_consistency_input.json \
  --output-json logs/publication/checkpoint_consistency.json \
  --output-md logs/publication/checkpoint_consistency.md
uv run --no-sync python -m experiments.checkpoint_consistency \
  --input docs/publication/reference/metadata_checkpoint_consistency_input.json \
  --output-json logs/publication/metadata_checkpoint_consistency.json \
  --output-md logs/publication/metadata_checkpoint_consistency.md
```

## Figures

Regenerate the [figure examples](results.md#figure-examples) locally:

```shell
uv run --no-sync python docs/publication/reference/figures/create.py
```

This writes PNG previews and editable SVGs beside the script, including three simplified figures
linked from [the presentation figure reference](../publication_presentation.md) and the Phase 2 pilot
holdout comparison from `source_transfer_pilot_results.json`. It also reads the two reviewed
checkpoint ledgers, aggregate bootstrap/coverage ledgers, and legacy tables in `results.md`;
no HPC access or training is needed. Checkpoint-context dots remain descriptive.
Legacy curves explicitly mark intervals unavailable where paired prediction/partition artifacts are absent.

## Audits and continuations

The completed [audit snapshots](audits.md) are retained. Re-audit when relevant inputs change:
`publication.audit` inventories processed data; `publication.audit-splits` checks original partitions;
`publication.audit-metadata-pairing` requires an exact match to frozen COD-only manifests before a new metadata comparison.
Passing an integrity audit does not approve a scientific choice or build augmented caches.

Both patience-20 campaigns are complete. Any separately requested future continuation must use
`publication.prepare-continuation` before build/submission: dry-run first, `--yes` for independent,
checksum-verified checkpoint copies and fresh W&B identities. All parents must be complete.
Preserve parent outputs and frozen lineage; never hardlink mutable checkpoint copies.
