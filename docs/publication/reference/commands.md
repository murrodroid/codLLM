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

### Frontier regression tests

The [experiment guide](results.md#frontier-experiment-guide) explains the research questions and
measurements. These CPU checks exercise the implementation on synthetic fixtures. Run any one
module independently from the repository root with the development dependencies installed.

```shell
uv run --no-sync pytest -q tests/test_publication_evaluation.py
uv run --no-sync pytest -q tests/test_frontier_search.py
uv run --no-sync pytest -q tests/test_beam_set.py
uv run --no-sync pytest -q tests/test_frontier_rerank.py
uv run --no-sync pytest -q tests/test_council_referral.py
uv run --no-sync pytest -q tests/test_frontier_entropy.py
uv run --no-sync pytest -q tests/test_frontier_round.py
uv run --no-sync pytest -q tests/test_frontier_archive_review.py
```

| Test module | What the checks establish | Historical experiment |
|---|---|---|
| [Publication evaluation](../../../tests/test_publication_evaluation.py) | Repeated descriptions get equal group weight. Older selected exports can supply missing metrics. | [Decoder trial](results.md#frontier-decoder-trial) |
| [Search](../../../tests/test_frontier_search.py) | Pair scores include both orders. Candidate expansion, legal path scores and paired reporting agree. | [A1–A3](#frontier-hierarchy-search-on-validation) |
| [Training loss](../../../tests/test_beam_set.py) | The opt-in recipe preserves old run identities. The combined loss supports backpropagation and matched validation. | [Beam and set training](#frontier-combined-training) |
| [Reranking](../../../tests/test_frontier_rerank.py) | Candidate additions and ties are deterministic. Linked folds prevent a row from supplying its own training label. | [B2 and B3](#frontier-reranking) |
| [Council referral](../../../tests/test_council_referral.py) | Donor groups stay separate from the test. Review thresholds and ties use the intended direction. | [Agreement control](#council-referrals-and-paired-b2-test) |
| [Entropy](../../../tests/test_frontier_entropy.py) | Identical members reproduce single-model entropy. Error counts use aligned records and fixed review budgets. | [Entropy and B2](#entropy-only-evaluation) |
| [Review methods](../../../tests/test_frontier_round.py) | Check fitting, ranking, adaptive review costs, sensitivity to repeated wording and unfiltered replay before exclusion. | [Internal test](#frontier-review-experiments) |
| [Archive review](../../../tests/test_frontier_archive_review.py) | Check checkpoint lineage, donor separation, common coding decisions, review counts and disagreement scenarios. | [Holdouts](#archive-excluded-frontier-review) |

The historical experiments below require the original private partitions and appropriate checkpoints.
Only aggregate reports and figures belong in this reference directory. The scenarios involving disputed
descriptions do not modify the source labels.

### Frontier hierarchy search on validation

Use an interactive H100 with the project environment and a fresh private output directory. Set
`CHECKPOINTS` to the durable checkpoint root and `OUTPUT` to the new destination before running
the [evaluation](../../../experiments/publication_frontier_search.py).

```shell
uv run --no-sync python -m experiments.publication_frontier_search \
  --checkpoints "$CHECKPOINTS" --output "$OUTPUT" --batch-size 64
```

The runner pins both original validation exports and the equal-weight contract. It loads only hierarchy
checkpoint 745216 for generation. Ordinary Frontier 808832 and the original greedy scores come from
their saved predictions. Identical input strings share a generation pass, then every original row is
scored against its own labels. Check the replay against saved greedy before interpreting differences.

- A1 uses four deterministic beams, zero length penalty and the original 43-token budget.
- A2 scores both orders of each distinct two-code candidate, even when search pruned an order.
  Compare the higher probability (`pair_max`) with their sum (A2). Other sets use the highest scored
  observed path. This approximates set probability for larger sets and repeated codes.
- A3 adds earlier stops and a greedy one-code extension to each beam when the budget permits.
  All paths are rescored with the original legal probabilities, including separator and EOS.

The correct-set coverage and first candidate of the reference size are diagnostics only.
Keep `candidates.json` and `predictions.parquet` private on DTU. Only the aggregate `summary.json`
belongs in the publication reference. The search helpers are in
[frontier_search.py](../../../experiments/frontier_search.py). Run the offline regression tests with
`uv run --no-sync pytest -q tests/test_frontier_search.py`.

### Frontier reranking

Use the frozen hierarchy search folder as `SEARCH` and a fresh private destination as `RANK`.
The original validation run used CPU preparation, A100 BF16 scoring and CPU evaluation. The selected
weight digests match the search and Frontier v1 ledgers. Keep requests, scored candidates and predictions
on the authorized host. Only `summary.json` and `slices.json` are aggregate reports.

```shell
uv run --no-sync python -m experiments.publication_frontier_rerank \
  --checkpoints "$CHECKPOINTS" --search "$SEARCH" --output "$RANK" --stage prepare
uv run --no-sync python -m experiments.publication_frontier_rerank \
  --checkpoints "$CHECKPOINTS" --search "$SEARCH" --output "$RANK" --stage rescore
uv run --no-sync python -m experiments.publication_frontier_rerank \
  --checkpoints "$CHECKPOINTS" --search "$SEARCH" --output "$RANK" --stage evaluate
```

[B2](../../../experiments/frontier_rerank.py) scores candidates by gradient-boosted estimates of exact
correctness using hierarchy scores, rank, set sizes, ordinary agreement and confidence, and historical
support. Fit weights give each validation description equal total record weight per candidate. Five folds
use connected COD and source-record groups shuffled with seed 777. The frozen base models used this
partition for checkpoint selection. No training-fold replicas of the original checkpoints were available.

B3 adds the ordinary set and up to four sets voted for by eight neighboring original training phrases.
Deduplicate before scoring. Preserve cached A3 scores and use the same legal likelihood for additional
sets, summing both orders for pairs and using sorted order otherwise. An unsupported set has missing
likelihood and cannot win by hierarchy score alone. B2 with B3 refits the same classifier on the larger pool.

### Frontier review experiments

Use the same frozen checkpoints and private `SEARCH` as above. Set `OLDER` to the original Frontier v1
scoring directory containing the detector, scoring metadata, two score shards and test predictions.
Use fresh private directories for `RANK`, `FULL` and `ROUND`. Run the validation preparation and
rescoring steps from [Frontier reranking](#frontier-reranking). The validation evaluation step is
unnecessary here. The following full-test preparation uses CPU, decoding uses BF16 on GPU, and the
last command uses CPU. Keep the two archived aggregate references in this directory for replay checks.

```shell
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$FULL" --stage prepare --full --ordinary "$OLDER/test_predictions.parquet"
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$FULL" --stage decode
uv run --no-sync python -m experiments.frontier_round --checkpoints "$CHECKPOINTS" \
  --older "$OLDER" --validation "$RANK" --test "$FULL" --output "$ROUND"
```

Only `$ROUND/summary.json` contains aggregate results for export. The
[driver](../../../experiments/frontier_round.py) checks score shards, model identities, donor and test
alignment, and reports differences from earlier counts. If the detector implementation changed, it
refits the earlier estimator on its original donor partitions. The four C1 models use the same five
linked folds for out-of-fold validation, then refit on all validation records for test. C1a and C1b
use decoder and training-history features. C1c and C1d add A3 likelihoods, margin, pool size and
agreement with the emitted set. C1b and C1d weight each description equally. All arms normalize weights
to the same sum and use B2's tree settings.

C4 multiplies an estimate of A3 pool coverage by the maximum conditional candidate score. Fit the
second stage only on validation examples with the answer present and normalize scores within each pool.
C6 uses 80 boosted Newton trees for logistic loss on error–correct pairs from ordinary features.
After the initial tree, add one unit of weight per crossed review cutoff and one for errors below the
first 20% of the queue. The pair control omits these additions. For combinations, average the midranks
of each indicated method with equal weight. No test labels set the weights or cutoffs.

The [review policies](../../../experiments/frontier_round_methods.py) use the original manifest order
for tied confidence, accepting earlier records first. C2 distinct reviews one record per description in
risk order before revisiting any. C2 adaptive spends up to half the budget on this first pass, then
prioritizes remaining records whose first review found an error. It assumes immediate, accurate feedback.
Every inspection counts. Adaptive queues can change membership across budgets. Additional precision
is reported only for nested queues. Tie sensitivity repeats the adaptive simulation with 50 seeded
shuffles within risk ties. The omission check rebuilds the row queue at the same percentage after
removing each of the ten most frequent descriptions separately.

Copy the aggregate to `docs/publication/reference/frontier_round.json`. Run
`uv run --no-sync python docs/publication/reference/figures/frontier_round.py` to rebuild the
CSV and comparison chart. The CSV retains the fixed-order simulation. The chart uses the median
adaptive count across shuffles where available.

#### Frontier internal test without disputed descriptions

Use the same frozen inputs and preparation above. Keep `ROUND` fresh and use the original
`frontier_round.json` as the unfiltered control. Create the private index from the same
undecided CSV used for [the archive comparison](#archive-excluded-frontier-review).

```shell
umask 077
uv run --no-sync python -m experiments.frontier_archive_sensitivity --keys-only "$CSV" > "$PRIVATE/exclude.json"
uv run --no-sync python -m experiments.frontier_round --checkpoints "$CHECKPOINTS" \
  --older "$OLDER" --validation "$RANK" --test "$FULL" --output "$ROUND" \
  --exclude-disputes "$PRIVATE/exclude.json"
```

This mode fits only the nine rankings shared with the archive evaluation. It checks every full-test
confusion matrix against the original record queues, then drops all occurrences of conflicting
descriptions and recomputes budgets. Keep all intermediate files private. Recover only
`$ROUND/summary.json` as `frontier_test_undisputed.json`. The figure driver checks that all three
populations used the same CSV digest and verifies curve values at 5%, 10% and 20% against raw counts.

### Entropy-only evaluation

Use the B2 validation artifacts above. Set `ORDINARY` to the verified original Frontier v1 test
predictions parquet. Use separate private output directories for `PAIR`, `FULL` and `ENTROPY`.
The original paths are under project storage. All three are temporary. Keep every input, request,
checkpoint and individual prediction on the authorized host.

```shell
for scope in paired full; do
  DEST="$PAIR"
  flag=""
  if [ "$scope" = full ]; then DEST="$FULL"; flag="--full"; fi
  uv run --no-sync python -m experiments.frontier_council_comparison \
    --checkpoints "$CHECKPOINTS" --output "$DEST" --stage prepare --ordinary "$ORDINARY" $flag
  uv run --no-sync python -m experiments.frontier_council_comparison \
    --checkpoints "$CHECKPOINTS" --output "$DEST" --stage decode
  uv run --no-sync python -m experiments.frontier_council_comparison \
    --checkpoints "$CHECKPOINTS" --output "$DEST" --stage fit --validation "$RANK"
done
uv run --no-sync python -m experiments.frontier_entropy --checkpoints "$CHECKPOINTS" \
  --output "$ENTROPY" --stage score
uv run --no-sync python -m experiments.frontier_entropy --checkpoints "$CHECKPOINTS" \
  --output "$ENTROPY" --stage entropy --paired "$PAIR"
uv run --no-sync python -m experiments.frontier_entropy --checkpoints "$CHECKPOINTS" \
  --output "$FULL" --stage decoder --paired "$PAIR" --ordinary "$ORDINARY"
```

Only `decode` and `score` use the GPU. The two final stages write separate aggregate `summary.json` files.
The [entropy experiment](../../../experiments/frontier_entropy.py) fixes the first member's codes.
Pool each member's next-token probabilities at the primary prefix, then average the resulting entropy
over non-stop steps. Compare with mean self-entropy and primary-only entropy. Fit isotonic error rates
on the first shared calibration group partition, then a binary decision cutoff on the second. Use raw
entropy for fixed budgets. B2 uses the cross-fitted validation cutoff and full validation refit, with
no test labels entering its fit. The full B2 analysis also exchanges rankings across the two
fixed sets of decoder errors. B2 and ordinary Frontier share a test set. Only their intersection with
the council test supports a paired comparison across families.

### Archive-excluded Frontier review

The [city specification](../../../runs/publication/frontier_b2_holdouts.toml) requires separate hierarchy
fits that exclude Copenhagen and Amsterdam respectively. Never score those archives with the all-source
hierarchy. Check ordinary frozen manifests before training, then supply `--hierarchy` with the corresponding
new run directory to check matching manifests before downstream fitting.

```shell
uv run --no-sync invoke experiments.plan --config runs/publication/frontier_b2_holdouts.toml --profile h100
uv run --no-sync python -m experiments.frontier_b2_holdouts --checkpoints "$CHECKPOINTS" --archive copenhagen
uv run --no-sync python -m experiments.frontier_b2_holdouts --checkpoints "$CHECKPOINTS" --archive amsterdam
```

The approved training array was submitted on 24 December 2026 from
`/work3/s234805/codllm-node/frontier-b2-holdouts-20261224`. Its generated manifest is under
`jobs/generated/frontier-b2-holdouts-20261224-122355-610555`. The two initial logs are
`logs/31096192_1.out` (Copenhagen) and `logs/31096192_2.out` (Amsterdam). Follow any resubmissions
by their own IDs. The H100 launcher used `--duration 2d` to allow two resubmissions after the initial
24-hour slot per city. Check completion markers and the final selected checkpoint before evaluation.

Run the [archive comparison](../../../experiments/frontier_archive_review.py) from a source tree containing
the evaluation scripts and `docs/publication/reference/holdout_correctness.json`. Set `CHECKPOINTS` to
the original checkpoint root and `PRIVATE` to an isolated private work area. Reuse Copenhagen's
checksummed December shards. Generate Amsterdam shards on GPU once per workspace using its
own ordinary checkpoint. The two temperatures use the full city-excluded validation set and
the archived October estimator on the first 2,000 validation rows respectively.

```shell
CPH=/work3/s234805/codllm-node/uncertainty-20261201/final/copenhagen
OCT=/work3/s234805/codllm/analysis/holdout-uncertainty-calibrated-20261025/source
AMS="$PRIVATE/amsterdam-scores"
uv run --no-sync python -m experiments.frontier_archive_review --archive amsterdam \
  --checkpoints "$CHECKPOINTS" --scores "$AMS" --legacy "$OCT/src/codllm/uncertainty/calibration.py"
for city in copenhagen amsterdam; do
  scores="$CPH"
  if [ "$city" = amsterdam ]; then scores="$AMS"; fi
  uv run --no-sync python -m experiments.frontier_archive_review --archive "$city" \
    --checkpoints "$CHECKPOINTS" --scores "$scores" --output "$PRIVATE/$city-ordinary.json"
done
```

The CPU loop fits the earlier detector on its original donor partitions and C1b on all validation
rows with inverse description frequency. For each city with a finished hierarchy, use the same
`city` and `scores` variables and set `HIERARCHY` to its final run directory. The first call uses
GPU. The second runs on CPU. Keep candidate files, score shards and predictions private.

```shell
common=(--archive "$city" --checkpoints "$CHECKPOINTS" --scores "$scores"
        --hierarchy "$HIERARCHY" --candidates "$PRIVATE/$city-candidates.json")
uv run --no-sync python -m experiments.frontier_archive_review "${common[@]}"
uv run --no-sync python -m experiments.frontier_archive_review "${common[@]}" --output "$PRIVATE/$city-full.json"
```

The [hierarchy stage](../../../experiments/frontier_archive_hierarchy.py) checks matching original
training, validation and holdout manifests before A3 generation. B2 and C1d use each city's
ordinary replay on both partitions. Score all queues against the same ordinary exact-set errors
at 5%, 10% and 20% within each whole city. The familiar, validation-only, unseen and code-count
slices describe these global queues. No city labels enter model fitting or cutoff selection.
Only the aggregate `*-ordinary.json` and `*-full.json` reports are eligible for recovery.

For an explicitly requested interim check, add `--interim-step "$STEP"` to both hierarchy calls
and use a separate output directory. Freeze the saved validation-best step before measuring any
archive outcomes. If training is active, copy its JSON files and model weights into a private
snapshot with the same `finetune/checkpoint-$STEP` structure, verify the checksums, and link its
`publication` directory to the original run. The evaluator checks the run path and best step in the
trainer state. Never write these measurements to the training run or use them to change selection.
The default path still requires the final export.

The coding report scores ordinary replay, greedy hierarchy, A3 and B2 against the full held-out
reference sets. Macro F1 uses reference-supported labels. Gains and losses count records relative
to ordinary replay. The batched hierarchy mask groups rows by the number of legal actions without
changing their order. The first 64 inputs of each partition also go through the original mask.
The experiment rejects any difference in greedy paths, beams, expanded candidates or scores on
these inputs. Treat interim results as exploratory and keep them separate from the final comparison.

For long searches the GPU stage writes private, checksummed shards beside the candidate file. To
resume an interrupted search, rerun the same GPU command with the same snapshot, input order,
device type, software and search code. A completed candidate file is never overwritten.

To measure sensitivity to the **undecided** disagreements sheet, create a private lookup with
the [sensitivity script](../../../experiments/frontier_archive_sensitivity.py). The CSV must use
the same normalized cause-of-death keys as the frozen manifests. The lookup contains salted
keys and candidate codes and must stay on authorized storage. Use a fresh aggregate destination.

```shell
umask 077
uv run --no-sync python -m experiments.frontier_archive_sensitivity "$CSV" > "$PRIVATE/options.json"
uv run --no-sync python -m experiments.frontier_archive_review "${common[@]}" \
  --disagreements "$PRIVATE/options.json" --output "$PRIVATE/$city-sensitivity.json"
uv run --no-sync python -m experiments.frontier_archive_lookup --archive "$city" \
  --checkpoints "$CHECKPOINTS" --scores "$scores" --disagreements "$PRIVATE/options.json" \
  --output "$PRIVATE/$city-lookup.json"
```

For interim results include the same step in `common` as for generation. The CPU stage opens this
index only after freezing predictions and rankings. It varies whole reference sets per description
for scoring, without editing any labels or sending the lookup to training. Once reviewers supply
decisions, evaluate their actual scope separately and retain the original benchmarks.

The [lookup simulation](../../../experiments/frontier_archive_lookup.py) independently fits
C1b and checks the archived ordinary selections against the replay. Verify the three original
true-positive counts against the main comparison before using the residual queue. For this
scenario only, remove every disputed key from review and allocate the same number of reviews
to the remaining records. Both lookup and manual correction are assumed perfect. The lookup
uses an inventory assembled across archives, so its score measures assisted workflow potential.

For **holdout exclusion**, use the same undecided CSV, the final checkpoints and the corresponding
private candidate files. Create the keys-only index once in private storage. Run the second command
for each city with `common` set as above.

```shell
umask 077
uv run --no-sync python -m experiments.frontier_archive_sensitivity --keys-only "$CSV" > "$PRIVATE/exclude.json"
uv run --no-sync python -m experiments.frontier_archive_review "${common[@]}" \
  --exclude-disputes "$PRIVATE/exclude.json" --output "$PRIVATE/$city-undisputed.json"
```

The index contains salted hashes of normalized descriptions with multiple distinct current code sets.
The scorer freezes the original rankings, excludes every matching holdout row, then recomputes all
three budgets within each remaining archive. It preserves the original manifest order for ties.
The `undisputed.corrected_accuracy` arrays give fractions correct across the entire retained population
at integer percentages from 0 to 100. Verify the full-city metrics against the corresponding final ledger
and the removed row and error counts against the lookup analysis. Only recover the aggregate report.

To reuse the exact two Amsterdam temperatures already fitted on its donor validation records, replace
the ordinary Amsterdam scoring command above with the following before candidate generation.

```shell
uv run --no-sync python -m experiments.frontier_archive_review --archive amsterdam \
  --checkpoints "$CHECKPOINTS" --scores "$AMS" \
  --temperatures-from docs/publication/reference/frontier_amsterdam_final_389300.json
```

This route verifies the ledger digest, ordinary checkpoint and split contract. Its score metadata
records the originating ledger digest in place of new calibration diagnostics. Expect a different
`scores_sha256` for Amsterdam and require identical full-city rankings and coding metrics.

### Council referrals and paired B2 test

These commands reproduce only the earlier agreement diagnostic. For entropy use the preceding section.
Use the original registry workbook at `data/raw/ICD10h_Masterlist_2024.xlsx`. Reserve a fresh private
directory `PRIVATE`. Run inference with the frozen council harness, then fit and analyze on CPU.

```shell
uv run --no-sync python -m experiments.publication_council \
  --root "$CHECKPOINTS/frontier-council" --output "$PRIVATE/out" --stage score
uv run --no-sync python -m experiments.publication_council \
  --root "$CHECKPOINTS/frontier-council" --output "$PRIVATE/out" --stage report
uv run --no-sync python -m experiments.council_referral_slices --output "$PRIVATE/out"
```

The [council study](../../../experiments/publication_council.py) uses the member 1 validation detector.
Split the separate shared calibration pool by alternating connected groups in seeded hash order. Fit
matched logistic models on one part and the final sigmoid and binary cutoff on the other. The cutoff
maximizes calibration decision accuracy with ties favoring fewer referrals. Use the same frozen primary
codes for all referral queues. See [the design](../../superpowers/specs/2026-12-13-model-council.md).

For the [paired comparison](../../../experiments/frontier_council_comparison.py), use a fresh `PAIR`
directory, the B2 validation artifacts above and `ORDINARY` pointing to the Frontier v1 test predictions
parquet. Prepare on CPU, decode on GPU, then fit and report on CPU.

```shell
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$PAIR" --stage prepare --ordinary "$ORDINARY"
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$PAIR" --stage decode
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$PAIR" --stage fit --validation "$RANK"
uv run --no-sync python -m experiments.frontier_council_comparison \
  --checkpoints "$CHECKPOINTS" --output "$PAIR" --stage report \
  --council "$PRIVATE/results.parquet" --summary "$PRIVATE/out/summary.json"
```

Use only the intersection of both original tests. Verify identities, inputs, source, record links,
language and unordered target sets. Refit B2 on all validation groups and use its winning candidate score
for referral. The B2 binary cutoff uses out-of-fold validation scores. The council scores target member 1
correctness. Applying the same queue to majority coding is a descriptive sensitivity check. Export only
the aggregate council summary, slices and paired JSON. Keep raw predictions and all model inputs private.

### Frontier combined training

The 23 December 2026 submission used an isolated project environment under
`/work3/s234805/codllm-node/frontier-beam-set-20261223`, with the durable codLLM storage root.
The [specification](../../../runs/publication/frontier_beam_set.toml) produces one run.
The historical commands below require separate approval before any repeat.

```shell
uv run --no-sync invoke hpc.build --config runs/publication/frontier_beam_set.toml --profile h100 --lucas
uv run --no-sync invoke hpc.submit --config runs/publication/frontier_beam_set.toml --profile h100 --lucas --duration 1w
```

Initial LSF job `31074980` uses `logs/31074980.out` in the project snapshot. Check the stable state under
`jobs/generated/frontier-beam-set-20261223-194006-176637/state/run-1/` across 24-hour allocations.
The submission permits seven automatic resubmissions for time-budget stops.

The output root is `$RUN_STORAGE_DIR/checkpoints/frontier-decoder-trial/beam-set-v1`.
After training completes, the repeated `--compare-validation-run` options request a
[paired comparison](../../../src/codllm/evaluation/validation_comparison.py) against both original
decoder fits. Look for `run-*/publication/validation_comparison.json`. Check the file separately from
the training marker. It compares greedy selected exports, verifies validation manifests and row identities,
and reports gains, losses and metric differences (combined minus baseline, in fractional units).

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
