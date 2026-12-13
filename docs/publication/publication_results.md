# Publication results

Updated 2026-12-10. Phase 1 and all ten Phase 2 runs are complete. Scores below are percentages and differences
are percentage points (pp).
Recipe notation is **balance floor / synthetic ratio / pretraining epochs**.

## Phase 0 — data and split checks

All 14 original-split integrity checks passed. The grouped split contains 1,372,247 training,
75,536 validation, and 76,929 test rows, with all five archives represented and no cross-partition
normalized-COD overlap. This establishes original-split integrity, not model performance or augmented-data integrity.
[Audit details](reference/audits.md).

Frozen-manifest verification on 20 October found **1,262 / 1,297 test labels (97.30%)** in original
historical training, covering **84,371 / 84,414 label occurrences (99.949%)**. Only 43 of 76,929 test
rows contain any historically unseen label. All 35 such distinct labels appear in the recorded
masterlist inventory. The split holds out descriptions, not label identities.
[Coverage by archive](reference/audits.md#frozen-training-label-coverage--2026-10-20).

## Exploratory response curves — 20/20 complete

These earlier runs used row splits, COD+age+sex, and seed 777.

| Comparison | Finding on pooled macro F1 |
|---|---|
| Balance floor | Floor 0 scored 74.49%; the best positive floor, 450, scored 73.16% (−1.33 pp). |
| Synthetic ratio | .30 scored highest at 73.58%, versus 72.03% without synthesis (+1.55 pp) and 73.37% at .60. |
| Pretraining dose | 4 epochs scored 73.32%, versus 72.42% without pretraining (+0.90 pp); 48 epochs was close at 73.27%. |

Floor and dose scores retain provisional history-peak provenance; synthesis uses selected checkpoints.
These curves are separate from the grouped-COD comparisons below.
Paired intervals are unavailable: original prediction exports and frozen partition manifests were not
found in their retained HPC output locations. Scalar scores alone cannot recover them.

![Legacy row-split response curves](reference/figures/legacy.png)

## Phase 1 — grouped-COD recipe and metadata comparisons

Eight recipes completed for each input regime at patience 10, followed by all 16 patience-20 continuations.
All use seed 777. Results are validation scores at the pooled-macro-F1-selected checkpoint; final test
evaluation was disabled. Equal-source reference macro F1 is a validation metric, not held-out-source performance.

### Patience 10 → 20

Pooled macro F1 improved in **6/8 COD-only recipes** (largest gain +0.99 pp) and **4/8 metadata recipes**
(largest gain +1.47 pp). The remaining recipes retained their parent checkpoints. All continuations
stopped below the unchanged 120-epoch ceiling; these are continuations, not independent seed repeats.

### Final patience-20 results

| Highest observed score | COD-only: recipe → score | COD+age+sex: recipe → score |
|---|---|---|
| Pooled macro F1 | 0 / .30 / 48 → **59.77%** | 0 / .30 / 4 → **59.85%** |
| Equal-source reference macro F1 | 0 / .60 / 48 → **71.16%** | 0 / .60 / 48 → **71.60%** |
| Micro F1 | 0 / .30 / 4 → **91.01%** | 0 / .30 / 48 → **90.40%** |

These are metric-specific leaders, not a reviewed overall recipe selection.

![Selected validation scores for all eight matched recipes](reference/figures/selected.png)

- **Floor 0 beats floor 450 on pooled macro F1 in all eight matched comparisons:** +0.41–2.26 pp
  for COD-only and +0.76–2.76 pp for metadata. This comparison includes the floor's upsample-copy perturbations.
- **Age+sex has mixed effects:** higher equal-source macro F1 in 6/8 recipes, but higher pooled macro F1
  in only 1/8 and higher micro F1 in 2/8. Age and sex were tested together.
- **More synthesis favors equal-source macro F1:** .60 beats .30 in 3/4 COD-only and 4/4 metadata comparisons.
  Pooled macro F1 improves in 3/4 and 2/4, respectively.
- **Longer pretraining is not consistently better:** 48 beats 4 epochs on pooled macro F1 in 2/4 COD-only
  and 3/4 metadata comparisons. Its equal-source macro F1 improves in 2/4 and 4/4, respectively.

![Matched changes in floor, synthesis, and pretraining](reference/figures/differences.png)

### Paired uncertainty

All 32 selected Phase 1 models were analyzed on the same 75,536 validation rows and 8,217 connected
COD/source-record groups. The analysis covers 144 pairs: 112 recipe pairs within an input/patience
campaign, 16 matched input comparisons, and 16 parent/continuation comparisons. Each method uses
10,000 shared group-weight draws, seed 777.

Paired-difference plots show **solid 95% Bayesian cluster-bootstrap intervals** and **dashed ordinary
bootstrap confidence intervals**. These are individual, exploratory intervals conditional on the
trained models and observed archive panel. They do not account for training-seed variability,
validation-based selection, or multiple comparisons.

The Bayesian analysis uses positive Dirichlet group weights to retain observed label support.
Ordinary resampling can omit rare labels: 1,143 of 2,533 source–label pairs occur in only one validation
group. Both methods and a fixed-label-support sensitivity are retained in the
[full interval tables and methods](reference/paired_intervals.md). Sparse-label generalization
uncertainty cannot be recovered from these observed groups alone.

The top two COD-only pooled-macro-F1 scores differ by **+0.236 pp**, with a Bayesian paired interval
of **[−0.245, +0.697] pp** and an ordinary-bootstrap interval of **[−0.966, +1.218] pp**.
Their ordering is unresolved by either interval.
Floor 0 has a positive pooled-macro-F1 Bayesian interval in seven of eight matched patience-20
comparisons and a positive ordinary-bootstrap interval in five of eight; the others cross zero.
All eight metadata pooled-macro-F1 ordinary-bootstrap intervals cross zero. These are conditional comparisons,
not evidence of seed robustness or an overall recipe-selection decision.

![Paired metadata differences](reference/figures/metadata_differences.png)

![Paired patience-continuation differences](reference/figures/patience_differences.png)

### Checkpoint consistency

The preceding ten-epoch mean and selected-checkpoint rankings differ. For COD-only, 0 / .60 / 4 has the
highest mean pooled macro F1 (59.15%); for metadata, 0 / .30 / 48 leads (58.98%).
These B−9…B windows describe checkpoint behavior, not seed uncertainty, and do not replace selected scores.

![Ten completed checkpoints preceding and including each selected checkpoint](reference/figures/consistency.png)

## Phase 2 — all five held-out archives

The enhanced recipe improved full-holdout reference macro F1 in every archive. Giving each archive equal
weight, the primary score rose from **23.55% to 28.01% (+4.46 pp)**. Ipswich had the largest gain.
Madrid was the only archive where micro F1 fell (−1.05 pp), despite higher reference macro F1 and block micro F1.

| Held-out archive | Plain reference macro F1 | Enhanced reference macro F1 | Change (pp) | Plain → enhanced micro F1 |
|---|---:|---:|---:|---:|
| Amsterdam | 10.70% | 12.79% | +2.09 | 57.41% → 59.63% |
| Belgium | 24.59% | 29.22% | +4.63 | 58.26% → 65.78% |
| Copenhagen | 51.68% | 55.30% | +3.62 | 58.38% → 64.05% |
| Ipswich | 19.47% | 28.00% | +8.53 | 54.62% → 62.78% |
| Madrid | 11.33% | 14.75% | +3.42 | 57.83% → 56.78% |

These are selected-checkpoint point estimates. The original train, validation, test and holdout manifest files
matched byte for byte within each archive pair. Paired intervals below cover the two pilots.
[Remaining six runs and secondary metrics](reference/results.md#phase-2b-results).

## Phase 2 — Belgium and Copenhagen pilots

All four pilots completed by 23 October; artifacts were verified on HPC on 25 October. The enhanced arm uses floor
0 / synthesis .30 / 48 pretraining epochs, with base COD perturbation applied at rate .50; the plain arm disables
the declared enhancements. Both use FLAN-T5-base, COD-only input, seed 777, patience 20, and the unchanged
120-epoch cosine schedule.

Scores are from the **full natural held-out archive**, using each arm’s internal-validation macro-F1-selected
checkpoint. Original train/validation/test/holdout manifests match within each pair, and prediction rows, labels,
COD groups, and record links were verified.

| Held-out archive | Rows | Plain reference macro F1 | Enhanced reference macro F1 | Enhanced − plain (pp) | 95% Bayesian paired interval (pp) |
|---|---:|---:|---:|---:|---|
| Belgium | 42,037 | 24.59% | 29.22% | **+4.63** | [+3.95, +5.24] |
| Copenhagen | 501,855 | 51.68% | 55.30% | **+3.62** | [+2.60, +4.31] |

Reference macro F1 is `pub_v1_macro_f1_ref`, averaged over labels present in the held-out archive. This differs
from pooled `macro_f1`, which also includes prediction-only labels.

| Held-out archive | Plain → enhanced micro F1 | Change (pp) | Plain → enhanced exact match | Change (pp) | Plain → enhanced block micro F1 (A00) | Change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Belgium | 58.26% → 65.78% | +7.52 | 52.38% → 61.64% | +9.26 | 69.09% → 76.74% | +7.65 |
| Copenhagen | 58.38% → 64.05% | +5.67 | 58.51% → 64.20% | +5.69 | 72.41% → 75.67% | +3.26 |

Block micro F1 (A00) groups labels by their first three ICD10h characters before scoring.

Intervals use 10,000 paired Bayesian connected-COD/record-group draws, seed 777. Ordinary-bootstrap sensitivity is
retained in the [detailed results](reference/results.md#phase-2-pilot-results). These are conditional comparisons
of trained models on the observed archives; they do not estimate training-seed or future-archive variation or
correct validation selection. No equivalence margin has been approved.

![Phase 2 full-holdout scores and paired differences](reference/figures/source_pilots.png)

### Predicting which full code sets are wrong

At 20% review, the detector combining decoder scores with historical wording caught 42.9% of Belgian
errors and 43.2% of Copenhagen errors. Entropy fitted on full internal validation caught 38.3% and
42.0%, respectively. The paired 95% Bayesian intervals for both gains include zero.
Both methods overestimated whole-archive accuracy. The combined detector forecast 74.1% for Belgium
and 90.0% for Copenhagen. The observed accuracies were 61.6% and 64.2%.
[Review-budget curves](reference/figures/holdout_correctness_review.png) ·
[Archive forecasts](reference/figures/holdout_correctness_forecast.png) ·
[Rare-code results](reference/figures/holdout_correctness_tail.png) ·
[Counts, intervals and method](reference/results.md#whole-code-set-correctness-on-the-two-held-out-archives)

## Phases 3–6 — no results recorded

| Phase | Comparison or assessment | Status |
|---|---|---|
| 3 | Ablations and baselines | No results. |
| 4 | Reduced-cohort split and training-seed sensitivity | No results. |
| 5 | Optional model scaling | No results. |
| 6 | Frozen internal/external evaluation and release | No results. |

## Evidence and figures

[Current scores](publication_progress.md), [earlier scores and scalar ledgers](reference/results.md),
and [study plan](publication_plan.md). All comparisons above describe this seed and these tested settings.

Regenerate the PNG and SVG figures from the local aggregate evidence with the figure script. [create.py](reference/figures/create.py)

```sh
uv run --no-sync python docs/publication/reference/figures/create.py
```
