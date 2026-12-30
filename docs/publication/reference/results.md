# Result reference

[Current progress and patience-20 scores](../publication_progress.md).

All results use seed 777 unless indicated. The three legacy curves used row splits and COD+age+sex input.
Their floor and pretraining tables retain provisional W&B history-peak provenance;
synthesis uses selected-checkpoint scores. They are separate from the grouped-COD campaigns.
No separate scores were recovered for the two `screening_controls.toml` cells.

The patience-10 tables report one selected checkpoint per row. Consistency tables show percentages
and descriptive checkpoint SD in percentage points. Full statistics can be regenerated from the
two aggregate inputs using the [documented commands](commands.md#checkpoint-consistency).

## Frontier experiment guide

The decoder produces a set of ICD10h codes. A review method orders records for human inspection.
Changing the order can improve the final result after review even when the automatic predictions stay fixed.
The [implementation checks](commands.md#frontier-regression-tests) use synthetic fixtures. The measurements
below use frozen historical partitions. All internal comparisons are exploratory because the test was reused.

### A — Decoding and training

| Test | What changed | Main observation |
|---|---|---|
| [Decoder trial](#frontier-decoder-trial) | Compare ordinary text decoding with equal or early-weighted losses on four code levels. | On validation, equal weighting raised record exact match from 87.57% to 88.26%. Early weighting reached 87.24%. The legal-text control still lacks a verified corrected export. |
| [A1](#frozen-hierarchy-search) | Search four beams instead of taking the best legal token at every step. | Gained 22 exact records over the matched greedy replay on 75,536 validation rows. |
| [A2](#frozen-hierarchy-search) | Score both orders of each pair and add their probabilities. Also test keeping only the higher score. | Summing gained one record over A1 and trailed the higher-score control by one. |
| [A3](#frozen-hierarchy-search) | Consider stopping at earlier complete codes or generating another code. | Added the correct set to 162 pools without changing the top prediction. |
| [Combined training loss](../publication_ideas.md#combined-beam-ranking-and-set-likelihood) | Train on the probability of all valid gold orders and penalize a high-scoring wrong beam. | Gradient, checkpoint and short training checks passed. No final matched accuracy result is recorded here. |

### B — Selecting candidates

| Test | What changed | Main observation |
|---|---|---|
| [B2](#candidate-ranking-and-expansion) | Fit boosted trees to estimate whether each A3 candidate is correct. | On validation, B2 improved description exact match and multi-code accuracy but lost 580 exact records against A3. On the [full internal test](#b2-on-the-full-decoder-test), B2 reached 85.98% versus 85.48% for ordinary Frontier. |
| [B3](#candidate-ranking-and-expansion) | Add the ordinary answer and alternatives from similar training descriptions. | The correct set became available on 3,207 more validation rows. The hierarchy still chose the same top set every time. |
| [B2 with B3](#candidate-ranking-and-expansion) | Fit B2 again with the larger candidate pool. | Lost 35 net exact records against B2 alone on validation, despite higher macro F1. |

### Council — Shared uncertainty

The [three members](#frontier-council) used different validation folds. For the [shared test](#council-referral-on-the-shared-internal-test)
we kept member 1's codes fixed. Mean entropy averaged each model's uncertainty along its own output.
Pooled entropy averaged the token distributions at the same member 1 prefixes before computing entropy.
At 20% review these methods found 10.27% and 19.27% of errors, respectively, versus 9.56% for member 1
alone. Uniform random review would find 20% in expectation. The earlier agreement diagnostic is reported
separately. Only [508 records](#common-decoder-and-council-test-records) overlapped with the decoder test,
so B2's perfect capture there does not apply to the full 76,929 records.

### C — Choosing records for review

The [internal review experiment](#frontier-review-experiments) compares queues against the same 11,172
ordinary Frontier errors. At 10% review each method selects 7,693 records. The original token entropy
ranking found 2,408 errors. The full-validation temperature variant found 2,350. Earlier learned controls
used decoder evidence, historical evidence, both together or boosted trees.

| Test | What changed | Main observation on the original internal test |
|---|---|---|
| C1a | Predict complete-set correctness from decoder and historical evidence, weighting each row equally. | Caught 579 errors at 10% review. |
| C1b | Give each distinct description equal total training weight. | Caught 4,302 using one neural checkpoint. |
| C1c | Add ten hierarchy features to C1a, retaining equal row weights. | Caught 1,153. |
| C1d | Combine description weighting with hierarchy evidence. | Caught 4,445. At 20% review, it caught 5,075 versus 5,079 in the B2 replay. |
| C2 | Review distinct wording first, then test prioritizing repeats after the first observed error. | Adaptive review was sensitive to which tied example came first. At 20% the median over shuffles was 6,052 catches versus 10,033 in manifest order. |
| C4 | Estimate whether the pool contains the answer, then rank candidates conditional on coverage. | Coverage alone caught 1,916 at 10%. Two stages caught 4,172. |
| C6 | Learn to order mistakes ahead of correct predictions, with extra weight near the review cutoffs. | Caught 1,751 at 10%, versus 1,916 for the unweighted pair control. |
| [Combinations](frontier_round.csv) | Average ranks across C1 variants, C4 and C6. | C1d with C4 caught 4,365 at 10%. Adding C6 reduced this to 4,320. |

### D — Archive transfer and disputed references

Here D groups the follow-up analyses. It does not designate a new model. Each city has its own
archive-excluded checkpoints and validation donors. [Model inputs and features](#what-the-archive-comparison-tests)
explain what the rankers can see.

| Test | Question | Main observation |
|---|---|---|
| [Full archives](#full-city-results-with-final-hierarchy-weights) | Do improvements transfer when training excludes the entire target archive? | At 20% review C1d caught 7,566 more errors than C1b in Amsterdam and 5,207 fewer in Copenhagen. [Interim weights](#full-city-results-with-interim-hierarchy-weights) are a separate progress check. |
| [Reference sensitivity](#sensitivity-to-consistent-coding) | How much could scores move if a single existing code set applied to every occurrence of each disputed description? | Depending on the choice, ordinary exact match ranged from 58.85% to 78.16% in Copenhagen and 51.54% to 71.03% in Amsterdam. These are bounds. |
| [Binding lookup](#sensitivity-to-consistent-coding) | What if an authoritative dictionary supplied both the correct label and the output for every disputed occurrence? | Before additional review, simulated accuracy reached 78.18% and 71.47%. This assumes a perfect dictionary and excludes the cost of making it. |
| [Exclusion](#frontier-internal-test-without-disputed-descriptions) | What happens when all occurrences of the same 522 disputed keys are removed wherever present and review budgets are recomputed? | At 10% review, C1b reached 98.37% internally. C1d reached 82.60% and 73.97% in the [two holdouts](#review-after-excluding-disputed-descriptions). These assume perfect review of the remaining records. |

**Reading the percentages.** The review budget divides inspected records by all eligible records.
Error capture divides errors found by all errors. Review precision divides errors found by inspections.
Accepted accuracy covers unreviewed records only. Overall accuracy after perfect correction equals
one minus the number of missed errors divided by all eligible records. Exclusion gives no credit for
removed descriptions. Expert adjudication and retraining remain separate from these simulations.

## Frontier validation results

Checked on DTU on 23 December 2026. All five fits had successful final logs, training and final-evaluation
completion markers, and saved selected weights. The table traces each retained run through its last allocation.
The original submission arrays were `30759425` for council and `30760033` for hierarchy.

| Fit | Seed | Retained run | Final LSF job | Finished (CET) | Selected step | Selected / stop epoch |
|---|---:|---|---|---|---:|---:|
| Council 1 | 777 | `run-30759425_1` | `30790526[1]` | 19 Dec | 678973 | 71 / 91 |
| Council 2 | 778 | `run-30775422_2` | `30848481[2]` | 22 Dec | 934900 | 100 / 120 |
| Council 3 | 779 | `run-30775422_3` | `30827645[3]` | 20 Dec | 497276 | 52 / 72 |
| Equal hierarchy | 777 | `run-30775423_1` | `30958138[1]` | 23 Dec | 745216 | 82 / 102 |
| Early-weighted hierarchy | 777 | `run-30760033_2` | `30790934[2]` | 20 Dec | 663424 | 73 / 93 |

All scores below are validation percentages at the macro-F1-selected checkpoint. We verified the selected
prediction digests and reference fingerprints. Record exact match counts equal full-code sets. Description
exact match averages that indicator within each normalized description, then weights descriptions equally.
F1 uses full codes and the saved publication metrics, including standard macro F1 (`pub_v1_macro_f1`).

### Frontier council

Each [member](../../../runs/publication/frontier_council.toml) has its own training and validation pools.
The scores cannot isolate seed effects or measure ensemble performance on the shared sealed test.

| Member | Exact / records | Descriptions | Record EM | Description EM | Sample F1 | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30,035 / 31,032 | 1,510 | 96.79 | 78.76 | 97.25 | 96.99 | 68.09 |
| 2 | 24,172 / 63,446 | 3,499 | 38.10 | 78.73 | 38.61 | 43.34 | 65.23 |
| 3 | 29,428 / 31,171 | 1,991 | 94.41 | 78.56 | 94.96 | 94.93 | 66.53 |

Member 2 matched only 37 of 34,282 records for its most frequent description. All 34,282 matched at the
three-character block level. This one description accounted for 34,245 of 39,274 full-code errors (87.2%).
Members 1 and 3 matched every record for their respective most frequent descriptions (17,270 and 5,791 rows).

### Frontier decoder trial

The [hierarchy fits](../../../runs/publication/frontier_decoder_trial.toml) and ordinary Frontier v1
(step 808832, epoch 89) shared a validation manifest checksum. All 75,536 rows aligned on row ID,
source, record ID, description hash, language and labels across 8,217 descriptions. Chapter and block
exact match compare sets of one- and three-character prefixes respectively.

| Decoder | Exact records | Record EM | Description EM | Chapter EM | Block EM | Sample F1 | Micro F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 66,150 | 87.57 | 78.59 | 96.01 | 91.84 | 88.71 | 89.22 | 59.77 |
| Equal | 66,671 | 88.26 | 78.31 | 97.28 | 92.82 | 89.43 | 90.04 | 59.91 |
| Early-weighted | 65,898 | 87.24 | 77.77 | 96.72 | 92.10 | 88.78 | 89.42 | 59.02 |

Against ordinary decoding, equal weighting gained 1,898 exact records and lost 1,377. Early weighting
gained 1,588 and lost 1,840. These are descriptive single-seed validation comparisons. The
[superseded legal-text control](../publication_ideas.md#hierarchical-icd10h-decoding) is excluded.

#### Frozen hierarchy search

On 23 December 2026, DTU interactive H100 job `31074089` ran A1–A3 together on the selected equal hierarchy
(step 745216). All arms use the same 75,536 validation rows and 8,217 normalized descriptions. The runner
decoded 8,378 distinct input strings with BF16 autocast in batches of 64, then restored the original row weights.
Ordinary Frontier and saved greedy use the original exports. The greedy replay changed 33 predictions relative
to saved greedy, gaining 3 exact matches and losing 7. The cause was not isolated. Use the replay for the
within-run comparison. All scores are percentages. Source F1 averages reference-supported macro F1 equally
across validation sources.

| Method | Exact rows | Record EM | Description EM | Single EM | Multi EM | Micro F1 | Source F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary Frontier | 66,150 | 87.574 | 78.593 | 87.583 | 87.525 | 89.218 | 70.103 |
| Saved greedy | 66,671 | 88.264 | 78.307 | 88.418 | 87.403 | 90.041 | 69.966 |
| Greedy replay | 66,667 | 88.259 | 78.282 | 88.419 | 87.359 | 90.036 | 69.914 |
| A1 · Four beams | 66,689 | 88.288 | 78.441 | 88.413 | 87.586 | 90.057 | 69.900 |
| Better of both pair orders | 66,691 | 88.290 | 78.465 | 88.413 | 87.604 | 90.055 | 69.975 |
| A2 · Sum both pair orders | 66,690 | 88.289 | 78.489 | 88.408 | 87.621 | 90.052 | 69.988 |
| A3 · Additional stops and continuations | 66,690 | 88.289 | 78.489 | 88.408 | 87.621 | 90.052 | 69.988 |

A1 gained 41 exact rows and lost 19 against the replay. A2 gained 55 and lost 32 against the replay.
The best-order control and A2 both rescore the same candidates, including the reverse of a two-code
prediction even when the beam pruned that order. Summing instead of taking the larger probability changed
44 predictions, gaining 13 and losing 14. A3 changed no top-ranked sets relative to A2.

| Candidate pool | Correct set present | Description-weighted coverage | Correct count present | Exact if given count |
|---|---:|---:|---:|---:|
| A1 | 69,312 | 87.402% | 75,006 | 66,951 |
| A2 | 69,312 | 87.402% | 75,006 | 66,944 |
| A3 | 69,474 | 89.059% | 75,535 | 67,034 |

The last column takes the highest-ranked candidate of the reference size. It uses gold information for
diagnosis only. Of A3's 8,846 errors, 2,784 had the correct set lower in the ranking and 6,062 lacked it
entirely. Perfect selection from this pool would give 91.975% record EM. This is a ceiling for these
candidates, not an estimate of a trained model's performance. The comparisons use one training seed.

[Aggregate ledger](frontier_search.json) · [Method and command](commands.md#frontier-hierarchy-search-on-validation)

#### Candidate ranking and expansion

On 24 December 2026 the exploratory validation comparison used the same 75,536 original records and 8,217
descriptions, before expert correction. B2 fits a candidate correctness model on four of five validation
folds and ranks the fifth. Linked descriptions and source records stay together. The underlying checkpoints
were selected on this validation partition. These are development results from one seed.

| Method | Exact rows | Record EM | Description EM | Multi EM | Macro F1 | Source F1 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary Frontier | 66,150 | 87.574 | 78.593 | 87.525 | 59.773 | 70.103 |
| Early-weighted greedy | 65,898 | 87.241 | 77.766 | 87.246 | 59.023 | 69.918 |
| Equal greedy | 66,671 | 88.264 | 78.307 | 87.403 | 59.911 | 69.966 |
| A3 | 66,690 | 88.289 | 78.489 | 87.621 | 59.840 | 69.988 |
| B2 on A3 | 66,110 | 87.521 | 79.931 | 88.364 | 61.771 | 70.898 |
| B3 using hierarchy scores | 66,690 | 88.289 | 78.489 | 87.621 | 59.840 | 69.988 |
| B2 with B3 | 66,075 | 87.475 | 79.988 | 88.469 | 61.995 | 70.843 |

B3 expanded correct-set availability from 69,474 to 72,681 records and from 89.059% to 91.168% of
description-weighted outcomes. The hierarchy selected the original A3 answer on every record. B2 gained
406 exact records and lost 986 against A3. One description lost 427 net matches. Adding B3 to B2 changed
295 predictions, gaining 59 and losing 94. Each B2 arm was fitted on its own pool.

The [subgroup counts](frontier_rerank_slices.json) distinguish one reference code from one occurrence
of a description in validation. Gains and losses compare B2 with A3. The last two rows overlap earlier rows.

| Validation subset | Records | A3 exact | B2 exact | B2 gains | B2 losses | B2 with B3 exact |
|---|---:|---:|---:|---:|---:|---:|
| Single code | 64,089 | 56,660 | 55,995 | 241 | 906 | 55,948 |
| Multiple codes | 11,447 | 10,030 | 10,115 | 165 | 80 | 10,127 |
| One occurrence | 6,212 | 4,725 | 4,822 | 191 | 94 | 4,829 |
| Single code and one occurrence | 1,676 | 1,075 | 1,118 | 74 | 31 | 1,115 |

[Aggregate ledger](frontier_rerank.json) · [Reproduction](commands.md#frontier-reranking)

### B2 on the full decoder test

The frozen internal test contained 76,929 records and 4,859 descriptions. B2 was fitted on the original
validation groups after estimating its binary cutoff on out-of-fold predictions. All labels precede the
planned expert corrections. B2 made 10,784 errors (85.98% exact, 80.60% by description). A3 made 10,883
errors and ordinary Frontier made 11,172 (85.48% exact, 78.91% by description). B2 gained 365 and lost
266 against A3. The largest error group contained 4,814 B2 errors.

The table treats an error as the positive condition and sending a record to review as a positive decision.
Accepted accuracy measures only records outside the queue. No reviewer performance is assumed.

| Model and ranking | Review | TP | FP | FN | TN | Error capture | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frontier, decoder + history | 10% | 1,012 | 6,681 | 10,160 | 59,076 | 9.06% | 85.33% |
| Frontier, calibrated entropy | 10% | 2,350 | 5,343 | 8,822 | 60,414 | 21.03% | 87.26% |
| B2 | 10% | 3,739 | 3,954 | 7,045 | 62,191 | 34.67% | 89.82% |
| Frontier, decoder + history | 20% | 2,731 | 12,655 | 8,441 | 53,102 | 24.45% | 86.28% |
| Frontier, calibrated entropy | 20% | 2,783 | 12,603 | 8,389 | 53,154 | 24.91% | 86.37% |
| B2 | 20% | 4,216 | 11,170 | 6,568 | 54,975 | 39.09% | 89.33% |

Holding all 11,172 ordinary Frontier errors fixed, the B2 queue caught 4,101 (36.71%) at 10% and 4,604
(41.21%) at 20%. This checks whether the ranking transfers to the earlier model's mistakes. Conversely,
the original decoder-plus-history queue caught 812 and 2,396 B2 mistakes. The original detector's 10%
and 20% counts reproduce the [published ledger](frontier_test.json). The earlier boosted method
captured 38.74% at 20% on ordinary Frontier, so the size of the gain depends on the comparator.

At 10% B2 caught 3,279 of its 9,958 single-code mistakes, including 239 of 305 on wording occurring once.
At 20% it caught 3,700 and 260 respectively. Widening the review queue from 10% to 20% added 477 errors
and 7,216 correct records. The separate validation-selected threshold of 0.6237 flagged 5,612 records
(3,013 errors and 2,599 correct records). Its binary decision accuracy was 86.52%.

![Error capture at two review budgets](figures/frontier_referrals.png)

[Full measurements](frontier_b2_test.json) · [Graph source](figures/frontier_referrals.py) ·
[Reproduction](commands.md#entropy-only-evaluation)

### Frontier review experiments

On 24 December 2026 we tested 28 rankings at three budgets with three review policies. The table
counts errors found among 11,172 ordinary Frontier mistakes in 76,929 records. Each column spends
exactly 3,847, 7,693 or 15,386 inspections. All results are exploratory on the reused internal test
with the original references. No new base model was trained. The hierarchy is the equal-weight fit.

| Record ranking | 5% | 10% | 20% |
|---|---:|---:|---:|
| Earlier decoder | 2,518 | 3,349 | 3,507 |
| Earlier history | 1,033 | 1,033 | 2,624 |
| Earlier decoder + history | 1,012 | 1,012 | 2,731 |
| Earlier boosted | 191 | 191 | 4,328 |
| Scaled entropy | 1,911 | 2,350 | 2,783 |
| Legacy entropy | 2,114 | 2,408 | 3,162 |
| Archived B2 | 3,032 | 4,101 | 4,604 |
| B2 replay | 3,072 | 4,156 | 5,079 |
| C1a ordinary, record weights | 579 | 579 | 4,106 |
| C1b ordinary, description weights | 3,292 | 4,302 | 4,330 |
| C1c ordinary + hierarchy, record weights | 1,153 | 1,153 | 4,696 |
| C1d ordinary + hierarchy, description weights | 3,469 | 4,445 | 5,075 |
| C4 pool coverage alone | 1,916 | 1,916 | 4,084 |
| C4 two stages | 3,284 | 4,172 | 4,585 |
| Pair ranking without budget weighting | 1,678 | 1,678 | 4,163 |
| C6 budget-weighted pairs | 1,751 | 1,751 | 3,777 |
| C1d + C4 | 3,385 | 4,365 | 5,065 |
| C1d + C4 + C6 | 3,294 | 4,320 | 4,324 |

**Replay check.** The earlier estimator implementation fingerprint changed. Refitting on the frozen
donor partitions reproduced all 18 earlier counts. The 35 known ordinary replay differences on
validation remained. Test emissions matched throughout. The original B2 candidate files had been
cleared. Regenerating with BF16 on H100 instead of A100 and refitting B2 changed its own error total
from 10,784 to 10,786. Its referral counts also changed. The cause remains unresolved. Paired
comparisons use the new B2 scores throughout. The archived results above remain separate.

**C1d and B2.** At 5%, C1d gained 408 mistakes and lost 11 relative to the replay. At 10% it gained
327 and lost 38. Removing each of the ten largest descriptions in turn and rebuilding the queues
left advantages of 134–578 and 57–774 respectively. At 20% the full-sample difference was −4 and
the omission range was −154 to +1. These ranges describe sensitivity, not sampling intervals.
The 10% queue caught 3,934 single-code errors against 3,639 for B2, including 259 versus 256 of
the 323 single-code errors on wording occurring once. The additional 7,693 inspections from 10%
to 20% found 630 errors for C1d and 28 for C1b. Equal counts at successive budgets in the table
mean that every additional inspected record was correct under the original references.

| C1d budget | TP | FP | FN | TN | Error capture | Review precision | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5% | 3,469 | 378 | 7,703 | 65,379 | 31.05% | 90.17% | 89.46% |
| 10% | 4,445 | 3,248 | 6,727 | 62,509 | 39.79% | 57.78% | 90.28% |
| 20% | 5,075 | 10,311 | 6,097 | 55,446 | 45.43% | 32.98% | 90.09% |

**C2.** Reviewing distinct wording first with C1d caught 1,012, 3,809 and 5,210 errors. Adaptive
review with C1d caught 2,810, 4,620 and 10,033 in manifest tie order. At 20%, this first inspects
one example of all 4,859 descriptions. Which example is first determines which groups expand.
Across 50 shuffles of tied scores, the medians were 2,810, 4,678 and 6,052. The 20% range was
5,922–7,759. The fixed-order result lies well outside that range. Against B2's adaptive median
of 6,081 at 20%, C1d offers no clear advantage. The combined C1d + C4 + C6 adaptive medians
were 2,818, 4,677 and 6,033. These simulations assume immediate correct feedback. We have no
reviewer timing or disagreement data to estimate corrections per hour.

**Changing the coder.** On the 10,786 B2 errors, C1d flagged 3,082, 4,059 and 4,689 versus
2,781, 3,796 and 4,693 for B2's own queue. The A3 pool lacked the correct answer on 2,860
test records. C4's coverage signal flagged 945 of these at 5% versus B2's 724, but only 1,485
versus 1,940 at 20%. C4's conditional coding made 10,867 errors, 81 more than B2.

[Chart](figures/frontier_round.png) · [All fixed-order comparisons](frontier_round.csv) ·
[Aggregate ledger and sensitivity checks](frontier_round.json) · [Reproduction](commands.md#frontier-review-experiments)

#### Frontier internal test without disputed descriptions

The [internal test](frontier_test_undisputed.json) and [both archive holdouts](#review-after-excluding-disputed-descriptions)
use the same 522 disputed descriptions. Of those, 26 occur on the internal test. Removing all 21,694
matching records removes 6,113 of 11,172 original errors (54.72%). The remaining 55,235 records
have 5,059 errors and 90.84% exact match before review. This is a change in the population.
No excluded record counts as corrected. Different training exclusions and baseline error rates
still distinguish the internal test from the two transfer studies.

Each cell gives the number of errors caught and whole-test exact match after perfect correction.
Budgets use the retained population and rely on individual review without propagating edits.

| Ranking | 5% (2,762 reviews) | 10% (5,524 reviews) | 20% (11,047 reviews) |
|---|---:|---:|---:|
| C1d | **2,640 · 95.62%** | 3,695 · 97.53% | **4,377 · 98.77%** |
| C1b | 2,564 · 95.48% | **4,160 · 98.37%** | 4,222 · 98.48% |
| B2 | 2,515 · 95.39% | 3,563 · 97.29% | 4,368 · 98.75% |
| Original token entropy | 1,969 · 94.41% | 2,278 · 94.97% | 3,127 · 96.50% |
| Scaled entropy | 1,202 · 93.02% | 1,890 · 94.26% | 2,750 · 95.82% |
| Decoder | 2,346 · 95.09% | 3,320 · 96.85% | 3,445 · 97.08% |
| History | 973 · 92.60% | 973 · 92.60% | 1,680 · 93.88% |
| Decoder + history | 952 · 92.56% | 952 · 92.56% | 1,843 · 94.18% |
| Boosted | 191 · 91.19% | 191 · 91.19% | 2,296 · 95.00% |

At 10% review, C1b catches 82.23% of remaining errors and 75.31% of reviewed records need correction.
C1d catches 73.04% of errors at 66.89% precision. The original entropy ranking catches 45.03% at
41.24% precision. All 27 unfiltered confusion matrices reproduced the previous internal experiment.
This is an exploratory comparison on a reused test set. No test labels were used to fit the rankings.

![Overall accuracy and review precision after dispute exclusion](figures/frontier_filtered_comparison.png)

[All nine rankings from 0% to 100% review](figures/frontier_filtered_comparison.csv) ·
[Vector figure](figures/frontier_filtered_comparison.svg) ·
[Reproduction](commands.md#frontier-internal-test-without-disputed-descriptions)

### Council referral on the shared internal test

The entropy comparison fixes member 1 as the coder (26,512 of 31,031 correct, 85.44%). The three coders
contribute token distributions. Mean entropy averages their individual scores on their own generations.
Pooled entropy takes the entropy of their mean next-token distribution at each prefix generated by member 1.
The [implementation](../../../experiments/frontier_entropy.py) excludes padding and EOS. No voting determines
codes or review order. A positive means referral and an actual positive means a coding error.

| Ranking | Budget | TP | FP | FN | TN | Error capture | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary entropy | 10% | 271 | 2,833 | 4,248 | 23,679 | 6.00% | 84.79% |
| Mean entropy | 10% | 193 | 2,911 | 4,326 | 23,601 | 4.27% | 84.51% |
| Pooled entropy | 10% | 746 | 2,358 | 3,773 | 24,154 | 16.51% | 86.49% |
| Primary entropy | 20% | 432 | 5,775 | 4,087 | 20,737 | 9.56% | 83.54% |
| Mean entropy | 20% | 464 | 5,743 | 4,055 | 20,769 | 10.27% | 83.67% |
| Pooled entropy | 20% | 871 | 5,336 | 3,648 | 21,176 | 19.27% | 85.30% |

Pooled entropy found 746 errors at both 5% and 10% review. At 20%, 551 of its catches were single-code
records, versus 128 with primary entropy. It caught 107 of 178 single-code errors with unique wording
versus 87 for primary entropy. These are counts within the global queues. The single largest description
accounts for 3,319 of all 4,519 errors. Random review would catch 20% in expectation at a 20% budget.

For probability calibration, isotonic error rates used 468 linked groups, then an accuracy-maximizing
threshold used 467 disjoint groups. One description dominated fitting. The pooled Brier score was 0.358,
and the selected cutoff caught just 66 errors with 9 false positives. At fixed budgets, records are ordered
by raw entropy to retain distinctions that the calibration mapping merges. These exploratory internal
results are sensitive to archive composition and do not establish external performance.

#### Common decoder and council test records

The original tests overlap on 508 rows across 111 descriptions. One description has 216 records.
On 222 rows the order of target codes differed, with zero unordered set differences. The council scores
rank member 1's errors and B2 ranks its own. Each method uses a separate queue of the same size.

| Ranking | Budget | TP | FP | FN | TN | Error capture | Accepted accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2 | 10% | 33 | 18 | 3 | 454 | 91.67% | 99.34% |
| Pooled entropy | 10% | 23 | 28 | 9 | 448 | 71.88% | 98.03% |
| B2 | 20% | 36 | 66 | 0 | 406 | 100.00% | 100.00% |
| Pooled entropy | 20% | 24 | 78 | 8 | 398 | 75.00% | 98.03% |

[Entropy and common-test ledger](frontier_entropy.json) · [Reproduction](commands.md#entropy-only-evaluation)

<details>
<summary>Earlier agreement-based diagnostic, excluded from the entropy comparison</summary>

The three frozen coders scored the same 31,031 test rows across 2,465 descriptions. Their exact counts
were 26,512, 26,495 and 26,425. Majority coding with primary fallback reached 26,601 (85.72%).
The referral comparison fixes member 1 as the coder (85.44%, 4,519 errors). The council adds agreement
and validity features to its uncertainty model. Referrals simulate review opportunities. No records were sent.

Each member's original training and validation rows were checked for overlap with both shared partitions.
The 17,622 calibration records split into 468 connected groups for fitting (15,275 rows, 11,210 errors)
and 467 for sigmoid calibration and threshold selection (2,347 rows, 407 errors). A single description
accounted for 10,853 fitting errors, all unanimous. Test Brier scores were 0.12325 for the original
detector, 0.10065 for the recalibrated primary alone and 0.11028 with council features. Lower is better.

| Reviewed | Primary errors caught | Council errors caught | Primary accepted accuracy | Council accepted accuracy |
|---|---:|---:|---:|---:|
| 5% | 752 | 279 | 87.22% | 85.62% |
| 10% | 867 | 325 | 86.92% | 84.98% |
| 20% | 2,193 | 2,349 | 90.63% | 91.26% |
| 30% | 4,213 | 3,655 | 98.59% | 96.02% |
| 40% | 4,394 | 4,166 | 99.33% | 98.10% |
| 50% | 4,466 | 4,282 | 99.66% | 98.47% |

For the binary decision, a positive means referral and an actual positive means a primary coding error.
The fitted threshold maximizes binary decision accuracy on the sigmoid calibration portion. Review budgets
instead fix the number of records flagged. Both methods have a different objective from coding accuracy.

| Method | TP | FP | FN | TN | Binary accuracy |
|---|---:|---:|---:|---:|---:|
| Primary at 20% | 2,193 | 4,014 | 2,326 | 22,498 | 79.57% |
| Council at 20% | 2,349 | 3,858 | 2,170 | 22,654 | 80.57% |
| Recalibrated primary at 0.5 | 729 | 682 | 3,790 | 25,830 | 85.59% |
| Council at 0.5 | 119 | 474 | 4,400 | 26,038 | 84.29% |
| Recalibrated primary at fitted 0.5251 | 749 | 786 | 3,770 | 25,726 | 85.32% |
| Council at fitted 0.3936 | 61 | 193 | 4,458 | 26,319 | 85.01% |

At 20%, earlier manifest rows stay accepted on ties. Random boundary ties give 1,843.2 expected primary
catches and 1,798.5 council catches. All 733 council-only catches came from one repeated description with
3,319 unanimous errors. The council lost 577 other catches. Overall, 3,689 of 4,519 errors were unanimous.
For 668 records the primary had at most one third of the vote, and 623 of those predictions were wrong.
The council flagged 44 of these errors and the primary flagged 555.

| Subset at the fixed global 20% queue | Errors | Primary caught | Council caught |
|---|---:|---:|---:|
| Single code | 4,078 | 1,892 | 2,168 |
| Multiple codes | 441 | 301 | 181 |
| One occurrence | 444 | 358 | 207 |
| Single code and one occurrence | 178 | 138 | 89 |
| Outside the largest error group | 1,200 | 915 | 338 |
| Distinct descriptions with errors | 522 | 410 | 240 |

Subsets overlap. No queue was refilled within a subset. Distinct descriptions count any caught error
once per description. These are exploratory grouped internal results, with no external archive inference.

[Council ledger](frontier_council.json) · [Subgroups](frontier_council_slices.json) ·
[Reproduction](commands.md#council-referrals-and-paired-b2-test)

</details>

## Legacy: balance floor

7/7 complete. Fixed pretraining 32 epochs and synthesis .50.

| Floor | Macro F1 | Exact-match accuracy | Micro F1 | Sample F1 | Unseen-string macro F1 |
|---:|---:|---:|---:|---:|---:|
| [0](https://wandb.ai/codllmdev/codllm/runs/hfpg86ty) | 0.744945 | 0.960207 | 0.963972 | 0.964892 | 0.734134 |
| [100](https://wandb.ai/codllmdev/codllm/runs/u01po1qj) | 0.727998 | 0.958990 | 0.962712 | 0.963903 | 0.713292 |
| [200](https://wandb.ai/codllmdev/codllm/runs/qzz4cj80) | 0.729236 | 0.959814 | 0.963492 | 0.964639 | 0.714743 |
| [300](https://wandb.ai/codllmdev/codllm/runs/xzir6v5j) | 0.725513 | 0.959147 | 0.962941 | 0.964079 | 0.711659 |
| [450](https://wandb.ai/codllmdev/codllm/runs/1q6kfgnl) | 0.731604 | 0.959945 | 0.963565 | 0.964493 | 0.716200 |
| [600](https://wandb.ai/codllmdev/codllm/runs/45drv26d) | 0.728460 | 0.958768 | 0.962510 | 0.963776 | 0.712912 |
| [900](https://wandb.ai/codllmdev/codllm/runs/1y5t040t) | 0.722265 | 0.958362 | 0.962248 | 0.963526 | 0.704882 |

## Legacy: synthesis

7/7 complete. Selected-checkpoint scores recovered from HPC.

| Synthetic ratio | Macro F1 | Exact-match accuracy | Micro F1 | Sample F1 | Unseen-string macro F1 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.720257 | 0.958663 | 0.962226 | 0.963451 | 0.705909 |
| 0.15 | 0.725130 | 0.958833 | 0.962696 | 0.963858 | 0.709559 |
| 0.30 | 0.735801 | 0.959579 | 0.963328 | 0.964334 | 0.719855 |
| 0.45 | 0.732696 | 0.959330 | 0.963127 | 0.964188 | 0.718728 |
| 0.60 | 0.733740 | 0.959173 | 0.963042 | 0.964042 | 0.718112 |
| 0.80 | 0.732242 | 0.959487 | 0.963369 | 0.964416 | 0.715001 |
| 1.00 | 0.721462 | 0.958519 | 0.962445 | 0.963588 | 0.705950 |

## Legacy: pretraining dose

6/6 complete. Fixed floor 300 and synthesis .50.

| Pretraining epochs | Macro F1 | Exact-match accuracy | Micro F1 | Sample F1 | Unseen-string macro F1 |
|---:|---:|---:|---:|---:|---:|
| [Off](https://wandb.ai/codllmdev/codllm/runs/rteaq2lk) | 0.724188 | 0.959173 | 0.962906 | 0.964126 | 0.709637 |
| [4](https://wandb.ai/codllmdev/codllm/runs/k7y91n4g) | 0.733186 | 0.959814 | 0.963403 | 0.964464 | 0.717039 |
| [8](https://wandb.ai/codllmdev/codllm/runs/7h6a2o1i) | 0.726152 | 0.959330 | 0.963183 | 0.964323 | 0.712252 |
| [16](https://wandb.ai/codllmdev/codllm/runs/uoces8ry) | 0.720516 | 0.958663 | 0.962332 | 0.963572 | 0.702699 |
| [32](https://wandb.ai/codllmdev/codllm/runs/l5knr2o7) | 0.725513 | 0.959147 | 0.962941 | 0.964079 | 0.711659 |
| [48](https://wandb.ai/codllmdev/codllm/runs/uju97ibn) | 0.732698 | 0.959448 | 0.963366 | 0.964349 | 0.717854 |

## COD-only, patience 10

8/8 complete. Block micro F1 for the last two cells was not transcribed (—).

| Floor | Synthesis | Pretrain epochs | Best epoch | Stopped at epoch | Macro F1 | Micro F1 | Block micro F1 (A00) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](https://wandb.ai/codllmdev/codllm/runs/cvbcfp8q) | .30 | 4 | 70 | 80 | 0.593941 | 0.910057 | 0.945571 |
| [0](https://wandb.ai/codllmdev/codllm/runs/cfezy52r) | .30 | 48 | 65 | 75 | 0.593832 | 0.896024 | 0.937179 |
| [0](https://wandb.ai/codllmdev/codllm/runs/ytasoth7) | .60 | 4 | 46 | 56 | 0.585455 | 0.892143 | 0.928218 |
| [0](https://wandb.ai/codllmdev/codllm/runs/49wttgfv) | .60 | 48 | 57 | 67 | 0.592092 | 0.895769 | 0.935972 |
| [450](https://wandb.ai/codllmdev/codllm/runs/4d28c62y) | .30 | 4 | 49 | 59 | 0.578496 | 0.900891 | 0.934892 |
| [450](https://wandb.ai/codllmdev/codllm/runs/xjwaxnye) | .30 | 48 | 36 | 46 | 0.569893 | 0.825357 | 0.935400 |
| [450](https://wandb.ai/codllmdev/codllm/runs/wgfhan5j) | .60 | 4 | 60 | 70 | 0.582953 | 0.887947 | — |
| [450](https://wandb.ai/codllmdev/codllm/runs/gtqoizxs) | .60 | 48 | 57 | 67 | 0.585538 | 0.886960 | — |

## COD+age+sex, patience 10

8/8 complete. Reverified on HPC on 19 October.

| Floor | Synthesis | Pretrain epochs | Best epoch | Stopped at epoch | Macro F1 | Micro F1 | Equal-source reference macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](https://wandb.ai/codllmdev/codllm/runs/9srm65sx) | .30 | 4 | 41 | 51 | 0.583858 | 0.896024 | 0.696067 |
| [0](https://wandb.ai/codllmdev/codllm/runs/3attafr5) | .30 | 48 | 46 | 56 | 0.594859 | 0.892826 | 0.708416 |
| [0](https://wandb.ai/codllmdev/codllm/runs/4e720vb8) | .60 | 4 | 52 | 62 | 0.579446 | 0.892862 | 0.698041 |
| [0](https://wandb.ai/codllmdev/codllm/runs/1151ssnw) | .60 | 48 | 61 | 71 | 0.591692 | 0.868511 | 0.716040 |
| [450](https://wandb.ai/codllmdev/codllm/runs/mmd27wa0) | .30 | 4 | 41 | 51 | 0.570964 | 0.884850 | 0.690118 |
| [450](https://wandb.ai/codllmdev/codllm/runs/pgbhio8z) | .30 | 48 | 52 | 62 | 0.574810 | 0.883142 | 0.702997 |
| [450](https://wandb.ai/codllmdev/codllm/runs/qs7jjax3) | .60 | 4 | 54 | 64 | 0.576963 | 0.885845 | 0.706766 |
| [450](https://wandb.ai/codllmdev/codllm/runs/w0khafw6) | .60 | 48 | 34 | 44 | 0.576410 | 0.890184 | 0.708062 |

## COD-only continuation consistency

B-9 through B. Cells 1 and 4 inherit parent histories; the other six use child histories.

| Floor / synthesis / pretrain | Mean macro F1 | SD | Mean equal-source ref. macro F1 | SD | Mean micro F1 | SD |
|---|---:|---:|---:|---:|---:|---:|
| 0 / .30 / 4 | 58.7378 | 0.3616 | 70.1533 | 0.1737 | 89.8415 | 0.7179 |
| 0 / .30 / 48 | 59.1326 | 0.3609 | 69.6027 | 0.2294 | 89.1565 | 0.0611 |
| 0 / .60 / 4 | 59.1531 | 0.1974 | 69.8144 | 0.2801 | 89.4233 | 0.1037 |
| 0 / .60 / 48 | 57.9316 | 0.5449 | 69.9081 | 0.5391 | 88.9445 | 0.3241 |
| 450 / .30 / 4 | 57.5314 | 0.2115 | 69.7715 | 0.2691 | 89.3524 | 1.9862 |
| 450 / .30 / 48 | 57.1225 | 0.2681 | 68.4767 | 0.2422 | 83.2298 | 2.0596 |
| 450 / .60 / 4 | 57.9037 | 0.3114 | 69.9568 | 0.2733 | 88.7153 | 0.1118 |
| 450 / .60 / 48 | 58.5126 | 0.2437 | 70.5245 | 0.2786 | 89.1268 | 0.8637 |

## Metadata continuation consistency

B-9 through B. Cells 4–7 inherit parent histories; cells 1–3 and 8 use child histories.

| Floor / synthesis / pretrain | Mean macro F1 | SD | Mean equal-source ref. macro F1 | SD | Mean micro F1 | SD |
|---|---:|---:|---:|---:|---:|---:|
| 0 / .30 / 4 | 58.6630 | 0.6151 | 69.8157 | 0.2737 | 89.4611 | 0.1302 |
| 0 / .30 / 48 | 58.9754 | 0.3643 | 70.6665 | 0.3779 | 89.9216 | 0.3190 |
| 0 / .60 / 4 | 58.2256 | 0.3477 | 70.2060 | 0.3072 | 89.4808 | 0.0978 |
| 0 / .60 / 48 | 58.6055 | 0.3995 | 70.8584 | 0.3956 | 87.3488 | 1.1625 |
| 450 / .30 / 4 | 55.3280 | 0.7104 | 68.4877 | 0.2300 | 87.9178 | 0.6706 |
| 450 / .30 / 48 | 56.6657 | 0.3787 | 69.8488 | 0.2741 | 88.4867 | 0.6900 |
| 450 / .60 / 4 | 57.0862 | 0.3519 | 70.2991 | 0.3195 | 88.7524 | 0.5469 |
| 450 / .60 / 48 | 58.0812 | 0.1841 | 71.1164 | 0.1699 | 88.2537 | 0.1848 |

## Completion times

Times are CEST. Continuations retain the original 120-epoch schedule and resume from the parent best
checkpoint. Epochs trained after the fork include replay after that checkpoint; they are not new seeds.

### COD-only continuations

| Array index | Resume epoch | Best epoch | Stop epoch | Epochs trained after fork | Macro F1 change (pp) | Completed |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 70 | 70 | 90 | 20 | +0.000 | 2026-09-22 12:51 |
| 2 | 65 | 89 | 109 | 44 | +0.390 | 2026-09-23 14:35 |
| 3 | 46 | 83 | 103 | 57 | +0.992 | 2026-09-27 16:50 |
| 4 | 57 | 57 | 77 | 20 | +0.000 | 2026-09-25 19:18 |
| 5 | 49 | 60 | 80 | 31 | +0.177 | 2026-09-26 16:56 |
| 6 | 36 | 78 | 98 | 62 | +0.529 | 2026-09-28 22:03 |
| 7 | 60 | 79 | 99 | 39 | +0.273 | 2026-09-28 12:41 |
| 8 | 57 | 76 | 96 | 39 | +0.243 | 2026-09-28 15:27 |

Verified 5 October against HPC and W&B. All eight had completion markers, weights, prediction exports,
and no resume request. Initial array: `29456470[1-8]`; cells 3/6/7/8 resumed once under
`29484162` / `29499514` / `29503979` / `29504589`.

### Metadata parents and continuations

| Cell | Parent best / stop | Parent completed | Child best / stop | Epochs after fork | Macro F1 change (pp) | Child completed | Final LSF job |
|---:|---:|---|---:|---:|---:|---|---|
| 1 | 41 / 51 | 2026-10-11 16:37 | 66 / 86 | 45 | +1.4672 | 2026-10-15 19:24 | `29722255[1]` |
| 2 | 46 / 56 | 2026-10-09 10:38 | 57 / 77 | 31 | +0.2448 | 2026-10-16 09:39 | `29712380[2]` |
| 3 | 52 / 62 | 2026-10-10 11:03 | 70 / 90 | 38 | +1.0099 | 2026-10-15 21:05 | `29722256[3]` |
| 4 | 61 / 71 | 2026-10-11 22:11 | 61 / 81 | 20 | +0.0000 | 2026-10-14 13:10 | `29712380[4]` |
| 5 | 41 / 51 | 2026-10-10 15:25 | 41 / 61 | 20 | +0.0000 | 2026-10-15 07:17 | `29712380[5]` |
| 6 | 52 / 62 | 2026-10-12 03:12 | 52 / 72 | 20 | +0.0000 | 2026-10-15 15:52 | `29712380[6]` |
| 7 | 54 / 64 | 2026-10-12 07:11 | 54 / 74 | 20 | +0.0000 | 2026-10-15 18:25 | `29712380[7]` |
| 8 | 34 / 44 | 2026-10-12 16:40 | 79 / 99 | 65 | +0.7671 | 2026-10-17 19:53 | `29743372[8]` |

Verified 19 October on HPC; W&B status was not independently queried. All 16 had completion markers,
weights and prediction exports, with no resume requests. Parent array: `29599429[1-8]`.
Continuation array: `29712380[1-8]`; cells 1/3 resumed once and cell 8 twice.
Cell 2's initial dependency-setup exit was requeued before training and subsequently completed.
The [metadata ledger](metadata_checkpoint_consistency_input.json) retains completion timestamps,
paths, checksums, selected scores, and final scheduler evidence.

## Phase 2 pilot results

Recovered 25 October on interactive A100 job `29811901`. [Aggregate ledger](source_transfer_pilot_results.json).
Both original partition membership and frozen historical exposure match within each archive pair. All four
partition contents and both selected prediction exports per run passed their stored digest checks; saved weights
and trainer-state checksums are retained. No split was reconstructed and no model was retrained.

### Full-holdout scores

Scores are percentages. Reference macro F1 uses held-out target-label support; pooled macro F1 uses
target/prediction union support. Block metrics use the first three ICD10h characters.

| Holdout | Arm | Rows | Labels | Reference macro F1 | Pooled macro F1 | Micro F1 | Exact match | Sample F1 | Block micro F1 (A00) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Belgium | Plain | 42,037 | 986 | 24.5853 | 16.9045 | 58.2603 | 52.3848 | 59.0773 | 69.0893 |
| Belgium | Enhanced | 42,037 | 986 | 29.2199 | 19.8012 | 65.7805 | 61.6409 | 67.6709 | 76.7422 |
| Copenhagen | Plain | 501,855 | 389 | 51.6816 | 25.7415 | 58.3768 | 58.5099 | 58.8021 | 72.4072 |
| Copenhagen | Enhanced | 501,855 | 389 | 55.3007 | 27.2995 | 64.0489 | 64.1956 | 64.5920 | 75.6700 |

### Paired differences

Enhanced minus plain, in percentage points. Each method uses 10,000 shared connected COD/source-record group draws
per pair, seed 777. Bayesian intervals are 95% equal-tail intervals under Dirichlet(1,…,1) group weights;
ordinary-bootstrap intervals are nominal 95% percentile confidence intervals. Individual exploratory intervals are
conditional on these models and archives, without training-seed variance, validation-selection correction,
future-archive variance, or multiplicity adjustment. Positive Bayesian weights retain observed support; ordinary
resampling can omit rare labels. Fixed-support sensitivity is retained in the aggregate ledger.

| Archive | Rows | Connected groups | Reference labels supported by one group |
|---|---:|---:|---:|
| Belgium | 42,037 | 8,345 | 297 |
| Copenhagen | 501,855 | 2,525 | 153 |

| Holdout | Metric | Difference (pp) | 95% Bayesian interval | Ordinary-bootstrap interval |
|---|---|---:|---|---|
| Belgium | Reference macro F1 | +4.6346 | [+3.9526, +5.2353] | [+3.8402, +5.9573] |
| Belgium | Pooled macro F1 | +2.8967 | [+2.4372, +3.3119] | [+2.2264, +3.8820] |
| Belgium | Micro F1 | +7.5201 | [+3.3048, +13.9683] | [+2.7689, +13.5728] |
| Belgium | Exact match | +9.2561 | [+4.2413, +16.7443] | [+3.5999, +16.3447] |
| Belgium | Sample F1 | +8.5935 | [+3.6020, +16.1455] | [+2.9333, +15.7159] |
| Belgium | Block micro F1 (A00) | +7.6528 | [+3.5082, +14.0971] | [+2.9321, +13.7709] |
| Copenhagen | Reference macro F1 | +3.6191 | [+2.6003, +4.3134] | [+1.4846, +4.7465] |
| Copenhagen | Pooled macro F1 | +1.5579 | [+1.0612, +1.9098] | [+0.0024, +2.1861] |
| Copenhagen | Micro F1 | +5.6721 | [+2.4028, +10.8524] | [+1.9893, +10.5869] |
| Copenhagen | Exact match | +5.6857 | [+2.3835, +10.9075] | [+1.9690, +10.6571] |
| Copenhagen | Sample F1 | +5.7899 | [+2.4848, +10.9993] | [+2.0673, +10.7587] |
| Copenhagen | Block micro F1 (A00) | +3.2628 | [+1.1316, +6.6609] | [+0.7675, +6.5961] |

### Historical novelty, natural multi-COD, and frequency slices

Counts use the common original-history reference. Frequency strata include rows with any target label in the stated
training-frequency range and can overlap. These are slice point scores; the whole-archive intervals above do not
apply to individual slices.

| Holdout | Slice | Rows | Labels | Plain → enhanced reference macro F1 (%) | Plain → enhanced micro F1 (%) |
|---|---|---:|---:|---:|---:|
| Belgium | Seen COD | 7,662 | 184 | 58.14 → 57.94 | 82.94 → 85.76 |
| Belgium | Unseen COD | 34,375 | 980 | 23.88 → 28.76 | 53.77 → 62.17 |
| Belgium | Natural multi-COD | 6,747 | 750 | 25.00 → 31.28 | 54.55 → 58.88 |
| Belgium | Label frequency 0 | 723 | 313 | 11.76 → 15.03 | 13.85 → 15.07 |
| Belgium | Label frequency 1–9 | 1,702 | 404 | 16.02 → 20.54 | 15.95 → 17.08 |
| Belgium | Label frequency 10–99 | 2,499 | 455 | 26.19 → 31.18 | 31.46 → 39.11 |
| Belgium | Label frequency ≥100 | 38,967 | 713 | 30.59 → 35.67 | 61.82 → 69.47 |
| Copenhagen | Seen COD | 271,816 | 224 | 67.24 → 67.68 | 74.22 → 74.23 |
| Copenhagen | Unseen COD | 230,039 | 301 | 36.42 → 41.68 | 39.93 → 52.24 |
| Copenhagen | Natural multi-COD | 0 | 0 | — | — |
| Copenhagen | Label frequency 0 | 1,421 | 10 | 0.00 → 0.00 | 0.00 → 0.00 |
| Copenhagen | Label frequency 1–9 | 1,100 | 19 | 0.41 → 0.47 | 0.26 → 0.66 |
| Copenhagen | Label frequency 10–99 | 17,333 | 80 | 34.31 → 39.59 | 17.01 → 46.71 |
| Copenhagen | Label frequency ≥100 | 482,001 | 280 | 62.68 → 66.40 | 60.17 → 65.03 |

### Transfer eligibility

Eligibility counts and target recall use the recorded language/exposure inventories. “Historical” tests absence in
original historical training in the target language; “strict” also checks all adaptation exposure. Where support
differs by arm, recalls are not paired gains on a common subset. Belgium is Dutch (`nl`), like Amsterdam; archive
holdout alone does not establish language transfer.

| Holdout | Eligibility | Arm | Eligible rows | Eligible labels | Eligible targets | Eligible-target recall (%) |
|---|---|---|---:|---:|---:|---:|
| Belgium | Source | Plain | 41,630 | 817 | 48,581 | 60.08 |
| Belgium | Source | Enhanced | 41,630 | 817 | 48,581 | 68.14 |
| Belgium | Historical language | Plain | 4,079 | 188 | 4,146 | 11.87 |
| Belgium | Historical language | Enhanced | 4,079 | 188 | 4,146 | 15.07 |
| Belgium | Strict language | Plain | 4,079 | 188 | 4,146 | 11.87 |
| Belgium | Strict language | Enhanced | 4,079 | 188 | 4,146 | 15.07 |
| Copenhagen | Source | Plain | 500,434 | 379 | 500,434 | 59.12 |
| Copenhagen | Source | Enhanced | 500,434 | 379 | 500,434 | 64.98 |
| Copenhagen | Historical language | Plain | 500,434 | 379 | 500,434 | 59.12 |
| Copenhagen | Historical language | Enhanced | 500,434 | 379 | 500,434 | 64.98 |
| Copenhagen | Strict language | Plain | 500,434 | 379 | 500,434 | 59.12 |
| Copenhagen | Strict language | Enhanced | 500,434 | 379 | 500,434 | 64.98 |

### Completion and checkpoint consistency

Completion times are Europe/Athens (EEST, UTC+3 on these dates). Fine-tuning steps are the recorded cumulative
optimizer steps at final evaluation. All four runs stopped at best epoch + 20. The same epoch limit does not imply
equal compute.

| Holdout | Arm | Best / stop epoch | Best / final fine-tuning step | Completed (EEST) | Final LSF job |
|---|---|---:|---:|---|---|
| Belgium | Plain | 69 / 89 | 479,619 / 618,639 | 2026-10-22 00:29 | `29768824_4` |
| Belgium | Enhanced | 69 / 89 | 609,753 / 786,493 | 2026-10-23 10:29 | `29780694_3` |
| Copenhagen | Plain | 79 / 99 | 378,489 / 474,309 | 2026-10-21 10:37 | `29760677_2` |
| Copenhagen | Enhanced | 77 / 97 | 463,001 / 583,261 | 2026-10-22 05:21 | `29768821_1` |

The ten-epoch windows below end at the actual selected checkpoint, using its saved fine-tuning history.
Restored-best reevaluations are excluded. SD is descriptive checkpoint variation in percentage points, not a
confidence interval or training-seed estimate.

| Holdout | Arm | Window | Mean validation macro F1 (%) | SD (pp) | Mean validation micro F1 (%) | SD (pp) |
|---|---|---|---:|---:|---:|---:|
| Belgium | Plain | 60–69 | 64.4476 | 0.4457 | 97.2666 | 0.0275 |
| Belgium | Enhanced | 60–69 | 63.7086 | 0.3262 | 96.2739 | 0.1789 |
| Copenhagen | Plain | 70–79 | 62.0760 | 0.5852 | 89.1772 | 0.0239 |
| Copenhagen | Enhanced | 68–77 | 62.1571 | 0.3483 | 88.4054 | 0.2324 |

Allocation GPU-hours, actual final pretraining steps, and demographic slice results are not included in this
recovery. The approved pretraining ceiling is 48 epochs; it is not used as a substitute for measured compute.

## Phase 2b results

The six runs used the unchanged pilot recipe. Scores are fractions. Validation macro F1 selected the checkpoint.
The remaining score columns cover the full natural held-out archive. All six stopped 20 epochs after their best epoch.

| Archive | Arm | Holdout rows | Best / stop epoch | Validation macro F1 | Holdout reference macro F1 | Micro F1 | Exact match | Sample F1 | Block micro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Amsterdam | [Plain](https://wandb.ai/codllmdev/codllm/runs/0tj3hwnq) | 576,163 | 50 / 70 | 0.541260 | 0.107025 | 0.574115 | 0.528288 | 0.584315 | 0.739803 |
| Amsterdam | [Enhanced](https://wandb.ai/codllmdev/codllm/runs/6i9uazum) | 576,163 | 46 / 66 | 0.544212 | 0.127949 | 0.596296 | 0.557498 | 0.603564 | 0.762146 |
| Ipswich | [Plain](https://wandb.ai/codllmdev/codllm/runs/tw1p20lv) | 39,237 | 89 / 109 | 0.595857 | 0.194677 | 0.546227 | 0.408747 | 0.540145 | 0.639585 |
| Ipswich | [Enhanced](https://wandb.ai/codllmdev/codllm/runs/roap387c) | 39,237 | 95 / 115 | 0.591369 | 0.280014 | 0.627797 | 0.518669 | 0.636931 | 0.744891 |
| Madrid | [Plain](https://wandb.ai/codllmdev/codllm/runs/vxbuqrtb) | 365,420 | 83 / 103 | 0.664253 | 0.113320 | 0.578320 | 0.576197 | 0.588556 | 0.694950 |
| Madrid | [Enhanced](https://wandb.ai/codllmdev/codllm/runs/4j170xuk) | 365,420 | 84 / 104 | 0.656765 | 0.147473 | 0.567782 | 0.560637 | 0.576642 | 0.773900 |

Recovered on 10 December from each run’s `publication/predictions/holdout/full/selected.json` under
`checkpoints/publication-v1/source-comparison/`. Final LSF logs for Amsterdam (enhanced/plain) were
`29845660_1` / `29834986_2`, Madrid `29845904_3` / `29850556_4`, and Ipswich `30503375_5` / `30503375_6`.

## Aggregate inputs

- [Phase 2 pilot results](source_transfer_pilot_results.json): four completed models, two paired full-holdout comparisons, partition/checkpoint checksums, completion evidence, and Bayesian/ordinary-bootstrap intervals; recovered 25 October.
- [COD-only consistency](checkpoint_consistency_input.json): eight windows; recovered 5 October.
- [Metadata consistency and completion evidence](metadata_checkpoint_consistency_input.json):
  eight windows and all 16 parent/child completion records; recovered 19 October.
- [Paired Bayesian intervals](paired_bootstrap.json) and
  [ordinary-bootstrap sensitivity](paired_bootstrap_multinomial.json): all 32 Phase 1 selected models,
  144 comparisons, 10,000 draws per method, recovered on HPC on 20 October.
- [Complete paired interval tables and methods](paired_intervals.md), with
  [Bayesian CSV](paired_intervals.csv) and [ordinary-bootstrap CSV](paired_intervals_multinomial.csv).
- [Frozen label coverage](label_coverage.json): historical-training label overlap, separately from
  masterlist/adaptation exposure; summarized in [audits](audits.md#frozen-training-label-coverage--2026-10-20).

Both ledgers contain scalar histories and provenance. Private row-level predictions and text-bearing
manifests remain in each HPC run's `publication/` directory.

## Figure examples

Examples for choosing the paper's presentation, not a recipe-selection decision.
[Regenerate all figures](commands.md#figures) with one local command; SVG copies sit beside each PNG.
The grouped-COD figures use both completed patience-20 campaigns, seed 777, and the same recipe order.
All metrics refer to the macro-F1-selected checkpoint. Equal-source reference macro F1 is a validation
screening metric, not held-out-source performance. Zoomed axes show small differences explicitly;
the new intervals are conditional on the selected models and observed archive panel, not seed intervals.
They do not correct validation selection or multiple comparisons.

### Selected scores

Each line joins COD-only and COD+age+sex scores for the same recipe. Use this for the performance overview.
Whiskers are 95% Bayesian cluster-bootstrap score intervals. Points retain the original selected scores;
nonlinear F1 can make the bootstrap distribution asymmetric or shifted, so a percentile interval need
not contain the original point. Use paired differences, rather than overlap of score intervals, for comparisons.

![Selected validation scores](figures/selected.png)

### Matched differences

Change one factor while holding the other two fixed. Positive values favor the named change;
the four recipe backgrounds are not independent seed replicates. The floor change includes
upsample-copy perturbations. The input comparison concerns age and sex together, not their separate effects.
Solid intervals are paired 95% Bayesian intervals; dashed intervals show ordinary multinomial-bootstrap
sensitivity. Both methods share each draw's connected-COD/linked-record weights between models.

![Matched recipe differences](figures/differences.png)

![Matched patience-10 recipe differences](figures/differences_p10.png)

### Input and patience comparisons

Metadata minus COD-only is paired within the same recipe and patience policy. Patience 20 minus 10
compares each continuation against its own completed parent. Identical retained checkpoints have zero
paired differences. Positive values favor adding metadata or the continuation, respectively.

![Matched input differences](figures/metadata_differences.png)

![Parent versus continuation](figures/patience_differences.png)

### Checkpoint context

Grey dots show the ten completed epochs B-9 through B; diamonds show selected scores.
An asterisk marks an inherited parent window. These correlated, selection-conditioned observations
describe preceding checkpoint behavior, not uncertainty across seeds or an equal-compute comparison.
Use this as supporting detail; it does not replace selected-checkpoint reporting.

![Checkpoint context](figures/consistency.png)

### Earlier response curves

Keep the legacy row-split curves separate. Lines connect tested settings without fitting a curve.
Floor and pretraining-dose scores retain provisional history-peak provenance and need selected-checkpoint
verification before final publication.
The retained legacy HPC roots contain no paired prediction exports or frozen partition manifests.
Their uncertainty is explicitly unavailable; no fresh split was reconstructed and no interval was invented.
[Artifact inventory](bootstrap_artifact_inventory.json).

![Legacy response curves](figures/legacy.png)

### Phase 2 pilot holdouts

Plain and enhanced scores on the full held-out Belgium and Copenhagen archives; lower panels show
enhanced-minus-plain differences. Plain uses direct fine-tuning without task pretraining, synthetic multi-COD,
or base COD perturbation. Enhanced uses 48 masterlist-pretraining epochs, synthetic multi-COD ratio .30, and
base COD perturbation rate .50. Both use floor 0 and no masterlist injection.
Block micro F1 (A00) groups labels by their first three ICD10h characters.
Solid intervals are 95% Bayesian group-bootstrap intervals; dashed intervals are
ordinary-bootstrap sensitivity. Checkpoints were selected using internal validation only. The figure covers the two October pilots.

![Full pilot holdout scores and paired differences](figures/source_pilots.png)

### Presentation figure reference

[publication_presentation.md](../publication_presentation.md) collects simpler figures with brief captions:
the pilot recipe's grouped-COD validation scores, plain/enhanced full-archive holdout scores, and paired holdout
differences. They share micro F1, block micro F1 (A00), and exact match, using the existing aggregate ledgers.
Validation remains explicitly labelled; this collection is not a presentation outline or a report of test scores.

The [COD-only interaction grid](figures/presentation_interaction.png)
([editable SVG](figures/presentation_interaction.svg)) displays all eight `cod-p20/` recipes from
[the aggregate ledger](paired_bootstrap.json). Floor 0/450, synthesis .30/.60, and pretraining 4/48 epochs
are crossed in five panels. Macro F1 is shown at chapter, block, and full-code level, followed by block and
full-code micro F1. All five panels and both floors use a shared 0–100% colour scale.
The [chapter macro F1 ledger](interaction_chapter_macro_f1.json) reports first-letter macro F1 calculated from
paired, checksum-verified validation predictions with the [chapter scorer](../../../experiments/publication_chapter_macro_f1.py).
The [block macro F1 ledger](interaction_block_macro_f1.json) retains `pub_v1_chapter_block_macro_f1`
from each run's `selected/val/selected.json` and its SHA-256 from the Phase 1 inventory. All scores use the
full-code-macro-F1-selected checkpoint on the shared 75,536-row grouped-COD validation split. The figure shows
point estimates for the COD-only runs.

The [rare-code accuracy figure](figures/presentation_tail_accuracy.png) compares the same four matched floor pairs
on nested validation cohorts defined by original historical training frequency. Accuracy is full-code-set exact
match on records containing any qualifying reference code. The nominal 5%, 10%, 25%, and 50% cutoffs include all
ties and cover 199, 263, 753, and 2,663 records. The overall reference covers all 75,536 records.
The [aggregate ledger](tail_accuracy.json) contains the denominators and exact-match counts for all eight models.
To reproduce it on HPC, run
`uv run --no-sync python -m experiments.publication_tail_accuracy --ledger docs/publication/reference/paired_bootstrap.json --output <aggregate-json>`
after sourcing `hpc/env.sh`.

The uncertainty figures now use **only enhanced models on the actual held-out Belgium and Copenhagen
archives**, with block micro F1 after three-character code collapse. They replace the earlier unscaled
validation/exact-match figures. The [old aggregate ledger](validation_uncertainty.json) remains as an analysis-history
record, not the data source for the current presentation figures.

[Entropy overview](figures/presentation_uncertainty.png), [0–30% close-up](figures/presentation_uncertainty_detail.png),
and [mean token log-probability companion](figures/presentation_uncertainty_logprob.png) use the
[calibrated holdout ledger](holdout_uncertainty.json). Temperature is fitted on frozen validation and applied to
scoring logits by the corrected production pipeline. Rankings use the existing stable sort and floor-count
coverage method; block F1 is recomputed on all retained original records. Holdout labels are not used to fit
temperature. These are descriptive rejection curves, without confidence intervals.

The frozen language inventories confirm Dutch exposure via Amsterdam for the Belgium-excluded model.
Danish is absent from the Copenhagen-excluded model's historical training and task adaptation, while
multilingual-backbone pretraining exposure is not established by these inventories.

| Held-out archive | Validation temperature | No records removed | 10% uncertain | 20% uncertain | 30% uncertain |
|---|---:|---:|---:|---:|---:|
| Belgium | 1.7633 | 76.74% | 79.83% | 84.54% | 86.75% |
| Copenhagen | 1.9450 | 75.67% | 81.59% | 86.78% | 89.57% |

Values are retained block micro F1 with the existing mean-token-entropy signal after temperature scaling.
Each temperature used 2,000 frozen validation records. The calibration-sample token NLL decreased from
0.05458 to 0.04109 for Belgium and 0.10212 to 0.06749 for Copenhagen; these are calibration-fit diagnostics,
not held-out calibration estimates. Fresh pipeline predictions differ from archived predictions on 42 Belgian
and 32 Copenhagen rows (74 of 543,892 total). Full-holdout block F1 differs by less than 0.004 percentage points
from the recorded values. The pipeline preserves observed non-monotonic curve segments.
Interactive H100 job `29814643` was verified `DONE`, and its SSH client closed.

### Whole-code-set correctness on the two held-out archives

The 1 December comparison ranks the same 42,037 Belgian and 501,855 Copenhagen records with each
method. A record is wrong if its emitted set of full ICD10h codes differs from the reference, including
an extra or missing code. Every original record counts. The two enhanced pilot checkpoints were frozen.
The rebuilt entropy baseline fitted its temperature to all 74,117 eligible internal validation records
for Belgium and all 50,505 for Copenhagen. The fitted temperatures were 1.8939 and 1.8079. The learned
detector combines decoder signals with code-set support from similar phrases in original training.
Its fitting, probability calibration and threshold development used separate groups within internal
validation. That validation set had already guided coder checkpoint selection. Archive labels were
used to score the finished methods. [Implementation plan](../../superpowers/plans/2026-12-01-uncertainty.md)

| Held-out archive | Records reviewed | Errors caught by original entropy | Errors caught by full-validation entropy | Errors caught by decoder + history | Extra errors caught vs full-validation entropy | Paired difference, pp (95% Bayesian interval) |
|---|---:|---:|---:|---:|---:|---:|
| Belgium | 20% | 38.4% | 38.3% | 42.9% | +754 | +4.68 (−1.67 to +19.32) |
| Belgium | 50% | 73.6% | 73.7% | 75.4% | +283 | +1.76 (−6.52 to +10.72) |
| Copenhagen | 20% | 41.5% | 42.0% | 43.2% | +2,240 | +1.25 (−8.54 to +12.27) |
| Copenhagen | 50% | 63.2% | 63.2% | 69.2% | +10,876 | +6.05 (−9.94 to +23.20) |

Belgium had 16,124 errors and Copenhagen had 179,686. At 20% review, even filling every slot with
an error could capture at most 52.1% and 55.9% of those errors. Historical evidence alone caught
43.5% and 43.8% at this budget. At 50% review, the accuracy of the records left for automatic coding
was 79.8% with entropy and 81.1% with the combined detector in Belgium, and 73.6% and 78.0% in Copenhagen.
Intervals use 10,000 shared Bayesian draws over connected wording and source-record groups within each
archive, seed 777. All four paired intervals include zero. [Error capture across review budgets](figures/holdout_correctness_review.png)

| Held-out archive | Observed exact accuracy | Full-validation entropy forecast¹ | Decoder + history forecast² | Combined detector's overestimate |
|---|---:|---:|---:|---:|
| Belgium | 61.6% | 74.7% | 74.1% | 12.5 pp |
| Copenhagen | 64.2% | 88.3% | 90.0% | 25.8 pp |

¹ The entropy forecast is the share of the new archive above a confidence cutoff calibrated to accuracy
on internal data. ² The combined forecast is the average predicted probability of a correct full code set.
A separate review cutoff chosen to flag 20% of internal threshold-development records flagged 56.0%
of Belgium and 17.2% of Copenhagen with the combined detector. [Archive accuracy forecasts](figures/holdout_correctness_forecast.png)

| Archive and reference-code frequency in original training | Wrong records | Errors caught by entropy at 20% review | Errors caught by decoder + history at 20% review |
|---|---:|---:|---:|
| Belgium, unseen | 721 | 50.3% | 56.4% |
| Belgium, seen 1–9 times | 1,667 | 38.9% | 51.0% |
| Copenhagen, unseen | 1,421 | 35.3% | 69.4% |
| Copenhagen, seen 1–9 times | 1,092 | 42.8% | 22.3% |

Each method took the top 20% of the entire archive. The table counts errors from each subgroup that
landed in that queue. A multi-code record can qualify for both frequency groups.
The regenerated emissions differed from the archived predictions on 42 Belgian and 32 Copenhagen
records. All methods here used the regenerated emissions. The aggregate also contains component-only
and boosted models, donor-cutoff performance, probability scores, and the expected capture when boundary
ties are broken at random. [Rare-code error capture](figures/holdout_correctness_tail.png) · [Aggregate results](holdout_correctness.json)

### Archive review baselines for C1b, C1d and B2

The [December Copenhagen ledger](holdout_correctness.json) records 179,686 errors among
501,855 ordinary predictions. Each cell below counts mistakes in the review queue. These are
archived controls for the [archive comparison](commands.md#archive-excluded-frontier-review).

| Copenhagen ranking | 5% (25,093 reviews) | 10% (50,186 reviews) | 20% (100,371 reviews) |
|---|---:|---:|---:|
| Decoder | 18,373 | 28,033 | 39,904 |
| History | 14,525 | 34,588 | 78,657 |
| Decoder + history | 14,774 | 38,899 | 77,677 |
| Boosted | 22,376 | 42,241 | 76,902 |
| Full-validation entropy | 23,498 | 42,141 | 75,437 |
| Legacy entropy | 17,221 | 41,612 | 74,658 |

Amsterdam's frozen ordinary selection at step 263350 had 254,953 errors among 576,163 records.
Compared with that selection the scored replay changed 538 predicted sets, gained 24 exact matches
and lost 91. Every queue uses the same replay and its **255,020 errors**. Copenhagen changed
32 outputs without changing any exact-match outcome. All 18 Copenhagen control counts reproduce
the December ledger. The [archive lookup check](commands.md#archive-excluded-frontier-review)
verified both original prediction digests, record identities and references.

#### Full-city results with final hierarchy weights

On 28 December 2026 the [archive comparison](commands.md#archive-excluded-frontier-review) used
the final validation-selected weights from the two completed exclusions. [Copenhagen](frontier_copenhagen_final_571235.json)
selected step 571,235 at epoch 95 and stopped at epoch 115. [Amsterdam](frontier_amsterdam_final_389300.json)
selected step 389,300 at epoch 68 and stopped at epoch 88. Both reports record the selected export
and checkpoint fingerprints. B2 and C1d were refitted separately on 50,505 and 47,291 donor
validation rows. Neither fit used the target city. All seven comparison queues and ordinary
scoring checksums matched the interim evaluation in both cities. The labels are unchanged.

**Referral.** Each cell counts ordinary full-set errors caught within a fixed percentage of all city
records. Parentheses give changes in errors caught since the interim checkpoint. B2 ranks by its
winning candidate's confidence. C1d ranks by the estimated correctness of the ordinary prediction.

| Archive | Queue | 5% reviewed | 10% reviewed | 20% reviewed |
|---|---|---:|---:|---:|
| Copenhagen | C1b | 24,973 | 47,218 | 83,298 |
| Copenhagen | C1d | 24,949 (+2,708) | 48,775 (+1,447) | 78,091 (−3,036) |
| Copenhagen | B2 | 22,191 (+81) | 41,889 (−3,724) | 81,034 (−1,440) |
| Amsterdam | C1b | 24,887 | 51,585 | 93,436 |
| Amsterdam | C1d | 28,296 (+54) | 52,042 (+98) | 101,002 (+5,527) |
| Amsterdam | B2 | 24,792 (−2,415) | 50,732 (+592) | 96,995 (−1,448) |

![Error capture with the final archive-excluded hierarchy checkpoints](figures/frontier_archive_review_final.png)

The plotted percentages divide errors caught by all 179,686 Copenhagen or 255,020 Amsterdam
ordinary errors. The review budgets below the columns divide reviewed rows by all 501,855 or
576,163 city records. [Editable figure](figures/frontier_archive_review_final.svg).

At 10% review C1d caught 1,557 more errors than C1b in Copenhagen and 457 more in Amsterdam.
At 20% it caught 5,207 fewer in Copenhagen and 7,566 more in Amsterdam. The Amsterdam gain
includes 2,421 additional single-code and 5,145 additional multi-code errors. Relative to B2 at 20%,
C1d captured 6,162 more single-code errors and 2,155 fewer multi-code errors in Amsterdam.

**Coding.** Exact match requires the entire unordered code set. Micro F1 pools codes and
macro F1 averages the classes supported by the reference. The last two columns give net changes
in correct records. The ordinary and greedy rows use the paired inference replay.

| Archive | Decoder | Exact sets | Exact match | Micro F1 | Macro F1 (ref.) | vs interim | vs ordinary |
|---|---|---:|---:|---:|---:|---:|---:|
| Copenhagen | Ordinary replay | 322,169 | 64.20% | 64.05% | 55.29% | — | — |
| Copenhagen | Greedy hierarchy | 315,495 | 62.87% | 62.68% | 54.34% | +6,767 | −6,674 |
| Copenhagen | A3 | 315,527 | 62.87% | 62.68% | 54.11% | +6,953 | −6,642 |
| Copenhagen | B2 | 318,447 | 63.45% | 63.36% | 54.30% | −3,117 | −3,722 |
| Amsterdam | Ordinary replay | 321,143 | 55.74% | 59.62% | 12.81% | — | — |
| Amsterdam | Greedy hierarchy | 327,043 | 56.76% | 60.51% | 12.73% | +7,380 | +5,900 |
| Amsterdam | A3 | 327,042 | 56.76% | 60.54% | 12.78% | +7,108 | +5,899 |
| Amsterdam | B2 | 326,592 | 56.68% | 60.57% | 13.08% | +4,783 | +5,449 |

B2 gained 1,819 exact matches and lost 5,541 relative to ordinary in Copenhagen. In Amsterdam
it gained 8,529 and lost 3,080. The C1 detectors only rank referrals. These results use the
equal-weight path objective. The separate beam-and-set training run is outside this comparison.

**Replay check.** I verified the selected hierarchy prediction digests and aligned every record
by its frozen row identifier and full reference set. The search harness decodes each distinct
input once in batches of 64. Both cities passed the original-mask check on 64 inputs from each
partition. The training export sometimes gave different answers to identical inputs (10 inputs
in Copenhagen, 45 in Amsterdam). The cause of the variation has not been isolated.

| Archive | Training export correct | Replay correct | Changed predictions | Distinct inputs affected | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Copenhagen | 315,498 | 315,495 | 2,948 | 33 | 2 | 5 |
| Amsterdam | 323,296 | 327,043 | 5,123 | 438 | 3,803 | 56 |

One repeated Amsterdam input accounts for 3,745 of the 3,747 net additional greedy matches.
Keep the training export's 56.11% exact match separate from the 56.76% search replay.
In a diagnostic rerun reproducing the entire Amsterdam report, all 3,745 occurrences were
wrong under ordinary decoding and correct under greedy replay, A3 and B2. This accounts for
68.7% of B2's 5,449 net gains over ordinary, leaving 1,704 across the other records. C1b, C1d
and B2 each routed none of those 3,745 at 5% and all of them at 10% and 20%. They contribute
zero to the difference in errors caught between those queues.

#### Review after excluding disputed descriptions

On 28 December 2026 I excluded all holdout occurrences of the 522 normalized descriptions
with conflicting current code sets in the [undecided CSV](#sensitivity-to-consistent-coding).
The remaining records can still contain coding errors. The exclusion changes the evaluation
population and budget only. Training, calibration, the final checkpoints and tie order are fixed.
All nine full-city queues and ordinary coding metrics reproduced the final report before filtering.
Amsterdam reused its [saved validation temperatures](commands.md#archive-excluded-frontier-review)
after GPU memory limits prevented refitting. The different calibration provenance changes the
score metadata digest.

| Holdout | Disputed keys | Rows removed | Errors removed | Retained rows | Retained errors | Initial exact match |
|---|---:|---:|---:|---:|---:|---:|
| [Copenhagen](frontier_copenhagen_undisputed_571235.json) | 209 | 97,015 | 70,191 | 404,840 | 109,495 | 72.95% |
| [Amsterdam](frontier_amsterdam_undisputed_389300.json) | 366 | 114,937 | 90,667 | 461,226 | 164,353 | 64.37% |

Each review budget is the indicated percentage of retained records, rounded up. At 5%, 10% and 20%
this gives 20,242, 40,484 and 80,968 Copenhagen reviews and 23,062, 46,123 and 92,246 Amsterdam
reviews. Each cell below shows the share of all retained ordinary errors caught. The JSON reports
store filtered results in `undisputed` and preserve full-city controls at the top level.

![Capture of remaining errors at each review budget](figures/frontier_archive_review_undisputed.png)

**Overall accuracy after review** equals one minus uncaught errors divided by retained records.
Every reviewed record receives the correct complete code set. All unreviewed records keep the
ordinary Frontier output. The excluded descriptions contribute neither credit nor cost in this scenario.
The earlier dictionary simulation included them and spent a larger absolute review budget.

![Overall exact match after perfect correction](figures/frontier_corrected_undisputed.png)

The shaded band spans the minimum and maximum of the six older methods at each budget. It is
a descriptive range. Labels give C1d accuracy. [Every integer budget and queue](figures/frontier_corrected_undisputed.csv)
· [Accuracy SVG](figures/frontier_corrected_undisputed.svg) · [Error capture SVG](figures/frontier_archive_review_undisputed.svg)

| Archive | Queue | Caught 5% | Caught 10% | Caught 20% | Accuracy 5% | Accuracy 10% | Accuracy 20% |
|---|---|---:|---:|---:|---:|---:|---:|
| Copenhagen | C1d | 20,177 | 39,073 | 74,082 | 77.94% | 82.60% | 91.25% |
| Copenhagen | C1b | 20,122 | 38,917 | 75,766 | 77.92% | 82.57% | 91.67% |
| Copenhagen | Decoder | 15,858 | 21,465 | 32,211 | 76.87% | 78.26% | 80.91% |
| Copenhagen | History | 10,998 | 27,729 | 61,479 | 75.67% | 79.80% | 88.14% |
| Copenhagen | Decoder + history | 12,690 | 30,351 | 61,723 | 76.09% | 80.45% | 88.20% |
| Copenhagen | Boosted | 18,627 | 36,356 | 66,678 | 77.55% | 81.93% | 89.42% |
| Copenhagen | Scaled entropy | 20,218 | 40,307 | 73,807 | 77.95% | 82.91% | 91.18% |
| Copenhagen | Legacy entropy | 20,170 | 39,787 | 72,563 | 77.94% | 82.78% | 90.88% |
| Copenhagen | B2 | 17,420 | 36,416 | 72,873 | 77.26% | 81.95% | 90.95% |
| Amsterdam | C1d | 22,742 | 44,294 | 83,527 | 69.30% | 73.97% | 82.48% |
| Amsterdam | C1b | 22,559 | 44,129 | 75,243 | 69.26% | 73.93% | 80.68% |
| Amsterdam | Decoder | 22,152 | 42,300 | 70,108 | 69.17% | 73.54% | 79.57% |
| Amsterdam | History | 15,561 | 31,143 | 61,743 | 67.74% | 71.12% | 77.75% |
| Amsterdam | Decoder + history | 20,827 | 36,121 | 69,322 | 68.88% | 72.20% | 79.40% |
| Amsterdam | Boosted | 21,110 | 42,044 | 81,328 | 68.94% | 73.48% | 82.00% |
| Amsterdam | Scaled entropy | 21,681 | 40,659 | 72,924 | 69.07% | 73.18% | 80.18% |
| Amsterdam | Legacy entropy | 21,823 | 40,784 | 73,483 | 69.10% | 73.21% | 80.30% |
| Amsterdam | B2 | 22,349 | 43,914 | 81,486 | 69.21% | 73.89% | 82.03% |

In Copenhagen scaled entropy caught 41 and 1,234 more errors than C1d at 5% and 10% review.
C1b caught 1,684 more than C1d at 20%. In Amsterdam C1d led C1b by 183, 165 and 8,284
errors, respectively. Its 20% gain included 4,426 single-code and 3,858 multi-code errors.
At that budget C1d also caught 2,199 more than the older boosted estimator.

#### Full-city results with interim hierarchy weights

On 25 December 2026 both training jobs were still running. These exploratory measurements
use snapshots of the saved validation-best weights taken before scoring, at step 84,182
(epoch 14) for [Copenhagen](frontier_copenhagen_interim_84182.json) and step 85,875 (epoch 15)
for [Amsterdam](frontier_amsterdam_interim_85875.json). The selected ordinary models are complete.
Training, validation and full holdout manifests match within city. The donor training and validation
counts are 919,849 and 50,505 for Copenhagen and 853,735 and 47,291 for Amsterdam.
The accelerated mask reproduced the original search on the first 64 inputs of each partition
in both cities. The Amsterdam search resumed from 40,960 verified inputs.

All coding metrics are percentages. Exact match requires the entire unordered code set.
Micro F1 pools individual codes. Macro F1 averages the classes supported by the reference.
Gains and losses are record counts relative to ordinary replay.

| City | Decoder | Exact sets | Exact match | Micro F1 | Macro F1 (ref.) | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|
| Copenhagen | Ordinary | 322,169 | 64.20 | 64.05 | 55.29 | — | — |
| Copenhagen | Greedy hierarchy | 308,728 | 61.52 | 61.29 | 53.89 | 3,952 | 17,393 |
| Copenhagen | A3 | 308,574 | 61.49 | 61.40 | 54.16 | 3,551 | 17,146 |
| Copenhagen | B2 | 321,564 | 64.08 | 63.95 | 55.24 | 2,746 | 3,351 |
| Amsterdam | Ordinary | 321,143 | 55.74 | 59.62 | 12.81 | — | — |
| Amsterdam | Greedy hierarchy | 319,663 | 55.48 | 59.44 | 11.96 | 7,119 | 8,599 |
| Amsterdam | A3 | 319,934 | 55.53 | 59.57 | 12.12 | 7,098 | 8,307 |
| Amsterdam | B2 | 321,809 | 55.85 | 59.92 | 12.53 | 5,177 | 4,511 |

Review counts below are **ordinary exact-set errors caught**. For B2 the priority is the
confidence in its best candidate, while the error target remains the ordinary emission.
The aggregate files include TP, FP, FN and TN for every queue. A positive means sent to review
and a true positive means that the ordinary prediction was wrong.

| Queue | Copenhagen 5% | 10% | 20% | Amsterdam 5% | 10% | 20% |
|---|---:|---:|---:|---:|---:|---:|
| Records reviewed | 25,093 | 50,186 | 100,371 | 28,809 | 57,617 | 115,233 |
| C1b | **24,973** | 47,218 | **83,298** | 24,887 | 51,585 | 93,436 |
| C1d | 22,241 | **47,328** | 81,127 | **28,242** | **51,944** | 95,475 |
| B2 | 22,110 | 45,613 | 82,474 | 27,207 | 50,140 | **98,443** |
| Decoder | 18,373 | 28,033 | 39,904 | 27,166 | 48,029 | 83,078 |
| History | 14,525 | 34,588 | 78,657 | 19,083 | 39,616 | 80,272 |
| Decoder + history | 14,774 | 38,899 | 77,677 | 23,219 | 43,135 | 85,909 |
| Boosted | 22,376 | 42,241 | 76,902 | 23,624 | 48,253 | 94,891 |
| Full-validation entropy | 23,498 | 42,141 | 75,437 | 24,084 | 46,513 | 85,221 |
| Legacy entropy | 17,221 | 41,612 | 74,658 | 24,422 | 46,658 | 85,401 |

![Share of ordinary errors caught by city and review budget](figures/frontier_archive_review.png)

The horizontal axis gives the fraction of all records reviewed. Cells divide captured errors by
179,686 in Copenhagen and 255,020 in Amsterdam. [Editable figure](figures/frontier_archive_review.svg).
Column leaders are descriptive. No holdout labels were used to select checkpoints or tune thresholds.

Every Copenhagen reference is a single code. In Amsterdam at 20% review, B2 caught 37,397
multi-code errors and 61,046 single-code errors, versus 27,696 and 65,740 for C1b. The net
advantage of 5,007 captures reflects 9,701 more multi-code errors and 4,694 fewer single-code errors.

#### Sensitivity to consistent coding

The undecided CSV (SHA-256 `3f0e4c7df7b440187f4d124dc5379b704f5888ecd1ce14ca116cd4972e507a3b`)
has 585 normalized descriptions. Only 522 have multiple distinct current code sets. Another 36
were resolved by harmonization or existing rules and 27 need source checks. Match by normalized
full text (Unicode NFC, case folding and collapsed whitespace, preserving accents and punctuation).
These counts measure overlap with a disagreement, without attributing fault to any coder.

| Full held-out archive | Disputed errors / ordinary errors | Disputed errors on wording seen in training / all errors on that wording | Errors on ten most consequential disputed descriptions |
|---|---:|---:|---:|
| Copenhagen | 70,191 / 179,686 (39.06%) | 69,571 / 69,573 | 47,981 |
| Amsterdam | 90,667 / 255,020 (35.55%) | 84,570 / 85,964 | 62,693 |

For **reference changes alone**, choose one current whole code set per disputed description and
apply it to every matched record. Freeze predictions. For each key, count predictions equal to
each permissible choice. Summing the smallest and largest counts separately, plus matches on
unaffected records, gives the possible endpoints. These are mathematical extremes, not forecasts.
For a paired comparison, bound the difference under the same choice for both decoders.
The training-mode scenario takes the unique most frequent eligible set in original training
outside the target archive. Leave absent, tied or unlisted winners unchanged. This scenario favors
agreement with training conventions. It has no standing as a reviewer decision.

| Archive | Active descriptions / affected records | Training-mode coverage | Ordinary exact match range | Ordinary under training mode | B2 under training mode |
|---|---:|---:|---:|---:|---:|
| Copenhagen | 209 / 97,015 | 197 keys, 96,292 rows | 58.85–78.16% | 75.99% | 75.80% |
| Amsterdam | 366 / 114,937 | 310 keys, 107,985 rows | 51.54–71.03% | 68.99% | 69.22% |

Training mode changes 79,100 Copenhagen references, gaining 69,109 matches and losing 9,929
for ordinary Frontier. It changes 86,342 Amsterdam references, gaining 78,883 matches and
losing 2,536. Under any shared choice from the current options, the B2 difference from ordinary
ranges from −1,148 to −395 matches in Copenhagen and −363 to +2,208 in Amsterdam. New code
sets, context-dependent decisions or retraining can fall outside these bounds.

For **binding lookup at inference**, assume a reviewed answer covers every occurrence of each
disputed description and becomes both the output and reference. This resolves 70,191 and 90,667
errors by construction. Allocate the original number of reviews to the remaining records in
unchanged C1b order. The table shows whole-archive exact match after perfect manual correction.
Zero review excludes the one-time cost of adjudicating the dictionary. No training gains are assumed.

| Archive and workflow | 0% | 5% | 10% | 20% |
|---|---:|---:|---:|---:|
| Copenhagen, ordinary + C1b | 64.20% | 69.17% | 73.60% | 80.79% |
| [Copenhagen, lookup + C1b](frontier_copenhagen_lookup.json) | 78.18% | 83.16% | 87.81% | 94.52% |
| Amsterdam, ordinary + C1b | 55.74% | 60.06% | 64.69% | 71.96% |
| [Amsterdam, lookup + C1b](frontier_amsterdam_lookup.json) | 71.47% | 76.31% | 80.69% | 87.75% |

The original 20% C1b queues caught only 1,285 and 6,146 disputed errors. After skipping dictionary
entries they capture 82,013 and 93,754 other errors, leaving 27,482 and 70,599 respectively.
The inventory includes the target archives. These figures describe an assisted workflow with a
curated inventory available. They cannot establish generalization to a future unseen archive.

![Error capture for disputed and other descriptions in the original C1b queues](figures/frontier_disputes.png)

Each bar uses the errors within that group as the denominator. The original C1b queue uses a
single budget across both groups. [Editable figure](figures/frontier_disputes.svg).

#### What the archive comparison tests

Each city has its own pair of FLAN-T5-base encoder–decoders. The input is the cause of death
alone, truncated at 256 tokens. The encoder reads the description once. The decoder attends to
that representation and the tokens already generated. Both fits use 12 encoder and 12 decoder
layers, width 768, 12 attention heads and gated GELU feed-forward layers of width 2,048.
The [source-exclusion specification](../../../runs/publication/frontier_b2_holdouts.toml)
inherits 48 epochs of adaptation and up to 120 fine-tuning epochs. Validation macro F1 selects
weights with patience 20. The target archive is excluded from training, model selection,
history retrieval and detector fitting. A phrase may still occur in another archive.

| Component | Operation | Output |
|---|---|---|
| Ordinary Frontier | Train on the code string with standard token cross-entropy. Greedily emit the next text token. | One code set, shared by all review comparisons |
| Greedy hierarchy | Encode each full code as prefixes of lengths 1, 3, 5 and 7. Train with equal-weight cross-entropy over legal branches. Choose the most likely legal action at each step, including stopping or continuing at code boundaries. | One code set |
| A3 | Search four beams with zero length penalty. Include earlier complete stops and one greedy extra code where it fits. Rescore complete paths, sum probabilities of both orders for pairs and take the best explored path for other set sizes. | Ranked distinct sets and a top prediction |
| B2 | Score each A3 candidate with 18 features covering likelihoods, margins, rank, set sizes, agreement with ordinary output, frequencies and support from similar training descriptions. | Best candidate for coding, maximum score for referral |
| C1b | Estimate whether the ordinary set is exactly right from nine decoder and eight history features. | Review score only |
| C1d | Add ten hierarchy features to C1b, including pool size, top size, score, gap, total log mass, agreement, overlap, symmetric difference, emitted set rank and score. | Review score only |

The nine ordinary decoder features are sum, mean and minimum token log probability, mean and
first-token entropy, token and code counts, and empty and malformed output flags. History uses
character TF–IDF with 2–5 character sequences and up to eight similar **other** training phrases.
The eight features measure nearest similarity, neighbor count, whole-set support, weakest
predicted code support, strongest omitted code support, missing neighbors, minimum log frequency
and whether a predicted code was unseen.

[B2](../../../experiments/frontier_rerank.py) learns candidate correctness. A missed reference
leaves every candidate negative. Only A3 candidates compete. [C1b and C1d](../../../experiments/frontier_round_methods.py)
learn ordinary prediction correctness directly. All three use histogram gradient boosting with
100 iterations, learning rate 0.07, at most 15 leaves per tree, L2 penalty 1 and seed 777. Each
validation description gets equal total weight across its occurrences. All validation rows
contribute to these fits. The scores establish a ranking without a separate probability calibration.

The older decoder, history and combined models use standardized logistic regression. The older
boosted model uses both feature groups and depth-three trees. They reserve grouped validation
partitions for fitting, sigmoid calibration and thresholds in approximate proportions 60/20/20.
The entropy controls rank mean token entropy with a temperature fitted on full validation or the
legacy first 2,000 rows. Fixed review percentages determine queue sizes in this comparison.

The two hierarchy runs train on the target path. The separate [beam and set experiment](../../../src/codllm/training/beam_set.py)
sums probability over all orders of each gold set during fine-tuning. Every eighth optimizer
step it searches four beams on up to 16 examples, then adds a 0.1-weighted hinge loss with
margin 1 against the highest-ranked wrong set found. Search selects negatives without gradients.
No council or beam-and-set-trained checkpoint participates in these archive results.

### Model-only and corrected-archive F1

The same uncertainty scores select records at 0%, 10%, …, 100% review, retaining earlier records in
frozen manifest order when confidence ties. Model-only micro F1 pools predictions and references on the
unreviewed subset. For whole-archive micro F1, each reviewed record contributes its complete reference
set as its final prediction. This credits every corrected reference code as a true positive and removes
all false positives and false negatives on those records. The simulation assumes perfect review.

At 50% review, the learned detector gave 81.70% full-code micro F1 on unreviewed records in Belgium
and 91.71% across the corrected archive. In Copenhagen the corresponding scores were 77.69% and 88.80%.
With full-validation entropy, the respective scores were 79.77% and 91.37% in Belgium, and 73.62% and
86.81% in Copenhagen. These are descriptive scores for the two frozen archives.
[F1 curves](figures/holdout_review_f1.png) · [All deciles and row counts](holdout_review_f1.json)

### Frontier internal test

The COD-only, floor-0, synthesis-0.30, 48-pretraining-epoch checkpoint `checkpoint-808832` was evaluated
on its 76,929 original test records across the five archives. Exact match was 85.48%, full-code micro F1
was 86.83% and three-character-block micro F1 was 88.73%. The fitted validation temperature was 2.1141
on 75,536 rows. The first-2,000 comparator gave 1.9307. Regenerating validation predictions in batches
of 32 gave a different full code set from the original selected export on 35 of 75,536 rows. All test
methods ranked identical emissions. Direct code-set replacement reproduced both F1 measures at every
decile for both methods.

At 20% review, the learned detector’s difference from entropy in error capture was −0.47 percentage
points (95% paired Bayesian interval −56.66 to +27.21). At 50% the difference was −34.72 points
(−62.39 to +20.59). These intervals use 10,000 shared draws over connected test wording and source-record
groups. The reported gains and losses describe the observed internal test population.
[Test figures and score table](../publication_presentation.md#e-frontier-model-on-its-internal-test-set) · [Aggregate measurements](frontier_test.json)

### Comparing uncertainty rankings across review goals

Selective-prediction studies distinguish two questions. Can the score rank failures early enough for
review, and does its numerical value predict the probability of being correct? The second question
requires comparing forecast accuracy with observed accuracy on each archive. For the first, the
precision–recall literature motivates counting an incorrect code set as the positive event and
measuring what fraction of a review queue consists of actual errors. We report average precision
over the entire ranking and a workload view of errors found in successive batches. [Ding et al.](https://arxiv.org/abs/1903.02050) · [Saito and Rehmsmeier](https://doi.org/10.1371/journal.pone.0118432)

The six methods rank the same emitted code sets *within each cohort*. The frontier checkpoint used
floor 0, multi-COD synthesis 0.30 and 48 pretraining epochs. Belgium and Copenhagen each use their
own archive-held-out checkpoint. We evaluated 76,929, 42,037 and 501,855 records respectively.
For each ranking and review budget, we replaced all selected predictions with their reference sets.
Full-code macro F1 averages the resulting per-code F1 across every code in the original cohort
references. Block macro F1 first collapses both sets to unique three-character prefixes. These
denominators stay fixed across budgets. The table gives corrected **whole-cohort** scores at 20%
review. Average precision (AP) instead uses the original exact-set errors and all score thresholds,
grouping equal scores. Each fixed-budget queue retains frozen manifest order within ties.

| Ranking | Frontier full / block F1 | Belgium full / block F1 | Copenhagen full / block F1 | Frontier error AP | Belgium error AP | Copenhagen error AP |
|---|---:|---:|---:|---:|---:|---:|
| Before review | 70.76 / 74.25 | 29.18 / 38.60 | 55.29 / 63.27 | — | — | — |
| Full-validation entropy | 86.15 / 88.74 | 70.34 / 78.16 | 76.38 / 84.59 | 27.87 | 65.25 | 63.19 |
| Decoder + history | 93.70 / 95.02 | 76.53 / 81.78 | 76.57 / 83.32 | 23.46 | 71.73 | 60.31 |
| History only | 94.52 / 95.58 | **78.91 / 83.62** | 77.06 / 84.58 | 25.70 | **71.96** | 58.07 |
| Decoder only | 88.63 / 91.99 | 71.45 / 78.43 | 67.70 / 72.82 | **38.00** | 67.50 | 42.70 |
| Boosted | **94.82 / 96.34** | 68.84 / 74.54 | **79.69 / 87.97** | 20.79 | 68.13 | **67.28** |
| First-2,000 entropy | 91.03 / 93.51 | 70.45 / 78.26 | 75.80 / 84.57 | 31.30 | 66.41 | 59.72 |

All entries are percentages. For context, random review would find 14.5, 38.4 and 35.8 wrong code
sets per 100 records, respectively. Within the first 10%, decoder only finds 44 errors per 100 on
the frontier test. Boosted finds just 2 there, yet yields the largest corrected macro F1 at 20%.
Counting wrong records and giving every code equal weight answer different review questions.
[Macro F1 gains](figures/review_macro_gain.png) · [Review yield by batch](figures/review_batch_yield.png) · [All budgets and counts](review_metrics.json)

**For prioritizing a fixed 20% of a new archive, use history only as the leading candidate.** This
supervised detector uses agreement with similar historical training examples. It caught the largest
share of all errors in both held-out archives. Its advantage over full-validation entropy was
5.26 percentage points in Belgium (95% paired Bayesian interval −1.79 to +21.14) and 1.79 points in
Copenhagen (−9.66 to +12.90). The advantage also depends on which tail matters. In Copenhagen,
history only caught 69.4% of errors involving a code absent from training and 23.1% involving a code
seen 1–9 times. Entropy caught 35.3% and 42.8%, respectively. The macro-F1 comparisons above are
point estimates. Both archives informed this recommendation, so its transfer to a third archive is
an open question. [Held-out measurements and paired intervals](holdout_correctness.json)

**For forecasting accuracy before review, none of the six has demonstrated reliable transfer across
both archives.** For example, history only forecast 74.2% exact accuracy in Belgium and 90.9% in
Copenhagen, against observed accuracies of 61.6% and 64.2%. A random labeled audit in a new archive
would directly estimate accuracy while leaving the uncertainty ranking available to prioritize the
remaining review. [Archive forecast measurements](holdout_correctness.json)
