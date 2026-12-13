# Preliminary results — presentation figure reference

Updated: 2026-12-01. This file collects figures for use in a presentation. It is a figure reference only,
not a slide deck, presentation outline, or script.

## A. Internal validation results

![Preliminary grouped-COD validation results](reference/figures/presentation_validation.png)

[PNG](reference/figures/presentation_validation.png) · [SVG](reference/figures/presentation_validation.svg)

**Caption:** Performance on 75,536 grouped-COD validation records, with all five archives represented.
This shows the COD-only enhanced recipe used for the archive-holdout pilots, rather than a tuning grid.
Validation guided checkpoint selection. The original training run disabled final test evaluation.
Section E reports the subsequent evaluation on its frozen internal test partition.

**Evidence:** [Phase 1 aggregate scores](reference/paired_bootstrap.json),
run `cod-p20/floor-0_synthetic-0.3_pretrain-48`,
[W&B](https://wandb.ai/codllmdev/codllm/runs/fd1a4c7714ad476f952a9ef75ddb0021).

### COD-only interaction grid

![Chapter, block, and full-code macro F1 beside block and full-code micro F1 for eight validation recipes](reference/figures/presentation_interaction.png)

[PNG](reference/figures/presentation_interaction.png) · [SVG](reference/figures/presentation_interaction.svg)

**Caption:** All eight COD-only recipes from the completed patience-20 campaign, evaluated on the same 75,536
grouped-COD validation records. The grid crosses balance floor (0 or 450), synthetic multi-COD ratio (.30 or .60),
and masterlist-pretraining duration (4 or 48 epochs). Macro F1 runs from chapter (first letter) to block
(first three characters) to full code. Micro F1 follows at block and full-code level. All five panels use
one 0–100% colour scale and each recipe's checkpoint selected by full-code pooled macro F1.
Values are point estimates, without intervals. All runs use seed 777; the patience-20 runs
continue the original patience-10 runs. These are validation results; final test evaluation was disabled.

The highest observed **chapter macro F1 is 94.32%** at floor 0, synthesis .60, and 4 pretraining epochs.
At floor 0 and synthesis .30, the **4-epoch** pretraining recipe has the highest observed block macro F1
(**66.20%**), full-code micro F1 (91.01%), and block micro F1 (94.56%). The **48-epoch** recipe leads on
full-code macro F1 (59.77%) and scores 65.97% on block macro F1.
[Chapter macro F1 scores](reference/interaction_chapter_macro_f1.json) · [Archived block macro F1 scores](reference/interaction_block_macro_f1.json) · [Phase 1 aggregate scores](reference/paired_bootstrap.json)

### Does the upsampling floor help on rare codes?

![Exact-match validation accuracy for floors 0 and 450 on four rare-code cohorts and on all records](reference/figures/presentation_tail_accuracy.png)

[PNG](reference/figures/presentation_tail_accuracy.png) · [SVG](reference/figures/presentation_tail_accuracy.svg)

The 1,493 distinct full ICD10h codes present in validation are ranked by the number of original historical
training records containing each code, before upsampling or synthesis. The 5%, 10%, 25%, and 50% cutoffs
correspond to **at most 1, 2, 9, and 42 training records**. Keeping ties includes 133, 176, 385, and 749 codes,
respectively. Each cohort includes every validation record containing at least one qualifying reference code.
Each record counts once, and only an exact match of its entire code set counts as correct. The shaded row
shows the same accuracy across all 75,536 validation records.

For the preliminary recipe (30% synthesis, 48 pretraining epochs), floor 450 raises exact matches from
15 to 18 among the 199 records at the 5% cutoff, and from 34 to 36 among the 263 at 10%.
Floor 0 scores slightly higher at 25%, at 50%, and overall. The smallest cohort includes 127 records
with a code absent from original historical training. These are descriptive results from one training seed.

[Aggregate counts](reference/tail_accuracy.json) · [Frozen prediction inventory and overall scores](reference/paired_bootstrap.json) ·
[Original label coverage](reference/label_coverage.json)

## B. Dataset-holdout results

![Plain and enhanced models evaluated on held-out archives](reference/figures/presentation_holdout.png)

[PNG](reference/figures/presentation_holdout.png) · [SVG](reference/figures/presentation_holdout.svg)

**Caption:** Full-archive evaluation on Belgium (42,037 records) and Copenhagen (501,855 records), with the named
archive excluded entirely from training. Plain uses direct fine-tuning; enhanced adds supervised masterlist
pretraining, synthetic multi-COD examples, and COD text perturbation. This October figure covers the two pilot archives.
Separate models were trained for the internal validation and each archive-held-out comparison.

**Evidence:** [Verified holdout results](reference/source_transfer_pilot_results.json).

### Companion figure: paired differences

![Enhanced-minus-plain holdout differences with paired Bayesian intervals](reference/figures/presentation_holdout_differences.png)

[PNG](reference/figures/presentation_holdout_differences.png) ·
[SVG](reference/figures/presentation_holdout_differences.svg)

**Caption:** Enhanced-minus-plain differences in percentage points. Whiskers are 95% paired Bayesian
COD/record-group bootstrap intervals from 10,000 draws. These describe uncertainty conditional on the trained
models and observed archives, without training-seed variation or validation-selection correction.
The [detailed comparison](reference/results.md#phase-2-pilot-results) retains ordinary-bootstrap sensitivity.

## C. Uncertainty on held-out Belgium and Copenhagen

![Enhanced-model block F1 after marking uncertain holdout records](reference/figures/presentation_uncertainty.png)

[PNG](reference/figures/presentation_uncertainty.png) · [SVG](reference/figures/presentation_uncertainty.svg)

**Caption:** Enhanced models evaluated on the actual excluded archives: Belgium (42,037 records) and Copenhagen
(501,855 records). The x-axis is the percentage marked uncertain and removed; the y-axis is block micro F1 on
remaining records, pooling predicted/reference codes after collapsing them to their first three characters (A00).
Higher mean token entropy is marked uncertain first. Every original holdout record retains its original weight.

The October analysis fitted temperature on the first 2,000 rows of each model's frozen validation split
using teacher-forced next-token NLL. It then applied the fitted temperature to token logits
before calculating the pipeline's uncertainty signals. Holdout labels do not enter calibration or signal selection.
The missing connection between the existing temperature fit and scorer was corrected on 25 October 2026.
Greedy predictions are unchanged by temperature scaling; token entropy and aggregate log-probability rankings
can change. Token calibration does not make the sequence score a calibrated probability of correct coding.

**Language scope:** These are archive-holdout models. Belgium is Flemish/Belgian Dutch, and Dutch is represented
in the Belgium-excluded model's Amsterdam training records. Danish is absent from the Copenhagen-excluded
model's frozen historical-training and task-adaptation inventories. This does not establish absence of Danish
from the multilingual backbone's original pretraining. Neither curve should be described as demonstrating
that both models had never trained on the held-out languages.

### Close-up: marking up to 30% uncertain

![Held-out block-F1 uncertainty close-up](reference/figures/presentation_uncertainty_detail.png)

[PNG](reference/figures/presentation_uncertainty_detail.png) ·
[SVG](reference/figures/presentation_uncertainty_detail.svg)

The same calibrated entropy curves, restricted to 0–30% marked uncertain.

### Companion: calibrated token log-probability ranking

![Held-out block F1 ranked by calibrated token log-probability](reference/figures/presentation_uncertainty_logprob.png)

[PNG](reference/figures/presentation_uncertainty_logprob.png) ·
[SVG](reference/figures/presentation_uncertainty_logprob.svg)

**Caption:** The same enhanced models and full holdout records, ranked by mean generated-token log-probability
from temperature-scaled logits; lower values are marked uncertain first. Both rankings use the shared production
scorer and risk-coverage implementation, exclude decoder-start/EOS/padding tokens, retain `floor(coverage × rows)`
records, and break equal-score ties by frozen manifest order. Plots connect observed points without smoothing,
retain at least 5% of records, and do not represent confidence intervals.

**Evidence:** [Aggregate calibrated holdout curves](reference/holdout_uncertainty.json), generated with
[publication_holdout_uncertainty.py](../../experiments/publication_holdout_uncertainty.py), which invokes
`codllm.uncertainty.end_of_training.run_end_of_training_uncertainty` and the existing coverage-ranking helper.
Frozen checkpoint and artifact checksums are verified before inference. Identical processed input strings are
scored once, then expanded to every original held-out row before block-F1 calculation. Raw scores and
calibration artifacts remain on HPC. The earlier unscaled validation/exact-match plots have been superseded;
[their aggregate ledger](reference/validation_uncertainty.json) remains solely as an analysis-history record.

The calculation completed on H100 job `29814643` (verified `DONE`; SSH client closed). Fresh pipeline predictions
changed on 74 of 543,892 holdout rows compared with the archived outputs; full-holdout block F1 differs by less
than 0.004 percentage points. Calibration diagnostics and selected curve points are in the
[reference results](reference/results.md#presentation-figure-reference).

## D. Predicting whole-code-set correctness on held-out archives

Both methods scored the same predictions on 42,037 held-out Belgian records and 501,855 held-out Copenhagen
records. A record counts as wrong if any full ICD10h code is missing or extra. The entropy baseline fitted
its temperature on all eligible internal validation records (74,117 for the Belgium pilot and 50,505 for
Copenhagen). The learned detector uses decoder confidence and the codes assigned to similar historical
phrases. It learns from correct and incorrect outputs on internal validation records drawn from archives
represented in the coder’s training. In each pilot the excluded archive supplies outcomes only for evaluation.

### How many errors reached review?

![Share of all wrong code sets caught as the review budget increases in Belgium and Copenhagen](reference/figures/holdout_correctness_review.png)

[PNG](reference/figures/holdout_correctness_review.png) · [SVG](reference/figures/holdout_correctness_review.svg)

Each method sends its least confident records to a reviewer. The percentages in the last two columns
give the share of **all wrong records in the archive** that reached the reviewer.

| Held-out archive | Records reviewed | Full-validation entropy | Decoder + history |
|---|---:|---:|---:|
| Belgium | 20% | 38.3% | 42.9% |
| Belgium | 50% | 73.7% | 75.4% |
| Copenhagen | 20% | 42.0% | 43.2% |
| Copenhagen | 50% | 63.2% | 69.2% |

At 20% review, the learned detector caught **754 additional errors in Belgium** and **2,240 in Copenhagen**.
Even a queue filled entirely with wrong records could catch at most 52.1% and 55.9% of each archive’s errors
at that budget. The history-only detector caught 43.5% and 43.8%, respectively. Fitting entropy on the first
2,000 validation records gave 38.4% and 41.5%, within half a percentage point of the full-validation results.
All four paired 95% Bayesian intervals for the learned detector’s gain over full-validation entropy include zero.

### What F1 does the finished archive achieve after review?

![Full-code and three-character-block micro F1 at 0–100% review for Belgium and Copenhagen. Left panels score unreviewed model output. Right panels score the whole archive after correction.](reference/figures/holdout_review_f1.png)

[PNG](reference/figures/holdout_review_f1.png) · [SVG](reference/figures/holdout_review_f1.svg)

At **10% review**, both panels use the same queue of least-confident records. The **left panels** score the
model on the remaining 90%. The **right panels** score all records, combining those model outputs with the
complete reference code sets for the reviewed 10%. This simulates a reviewer who corrects every missing
or extra code. Micro F1 pools code occurrences across the records being scored.

| Held-out archive | Review ranking | Full-code F1 at 0% review | Model F1 on remaining 90% | Whole-archive F1 after correcting 10% |
|---|---|---:|---:|---:|
| Belgium | Full-validation entropy | 65.78% | 68.54% | 71.68% |
| Belgium | Decoder + history | 65.78% | 70.90% | **74.04%** |
| Copenhagen | Full-validation entropy | 64.05% | 69.50% | **72.53%** |
| Copenhagen | Decoder + history | 64.05% | 68.61% | 71.72% |

The figure gives every 10-percentage-point step. Solid lines use full ICD10h codes. Dashed lines use
three-character blocks, as in section C. At 100% review, the corrected archive scores 100% by assumption.
Model-only F1 is undefined because no unreviewed records remain. [Measurements at every review budget](reference/holdout_review_f1.json)

### Could the methods predict accuracy on a new archive?

![Forecast and observed exact-match accuracy for the two held-out archives](reference/figures/holdout_correctness_forecast.png)

[PNG](reference/figures/holdout_correctness_forecast.png) · [SVG](reference/figures/holdout_correctness_forecast.svg)

| Held-out archive | Entropy forecast | Decoder + history forecast | Observed exact-match accuracy |
|---|---:|---:|---:|
| Belgium | 74.7% | 74.1% | **61.6%** |
| Copenhagen | 88.3% | 90.0% | **64.2%** |

The entropy forecast counts the share of records above a confidence cutoff learned on internal validation.
Averaging the learned detector’s predicted probabilities overestimated archive accuracy by **12.5 percentage
points in Belgium** and **25.8 points in Copenhagen**.

### Which rare-code errors reached the same 20% review queue?

![Errors caught at 20% review for records with previously unseen codes and codes seen one to nine times](reference/figures/holdout_correctness_tail.png)

[PNG](reference/figures/holdout_correctness_tail.png) · [SVG](reference/figures/holdout_correctness_tail.svg)

Each method reviewed 20% of the **whole archive**. Each percentage below is the share of wrong records
caught among those containing at least one reference code in the stated training-frequency group.
A record with multiple reference codes can belong to both groups.

- **Belgium.** For previously unseen codes, error capture rose from 50.3% with entropy to 56.4% with the
  learned detector. For codes seen 1–9 times, it rose from 38.9% to 51.0%.
- **Copenhagen.** For previously unseen codes, capture rose from 35.3% to 69.4%. For codes seen 1–9 times,
  it fell from 42.8% to 22.3%.

[Aggregate measurements](reference/holdout_correctness.json) · [Counts and paired intervals](reference/results.md#whole-code-set-correctness-on-the-two-held-out-archives)

## E. Frontier model on its internal test set

**codLLM Frontier v1** used COD-only input, balance floor 0, multi-COD synthesis 0.30 and 48 masterlist pretraining
epochs. Its selected checkpoint scored all 76,929 records in the original grouped-COD test partition.
All five archives contributed training and test records. The uncertainty detector learned from internal
validation outcomes, and the entropy baseline fitted its temperature on all 75,536 validation records.

![Full-code and three-character-block micro F1 before and after perfect review on the frontier internal test set](reference/figures/frontier_test_f1.png)

[F1 plot (PNG)](reference/figures/frontier_test_f1.png) · [SVG](reference/figures/frontier_test_f1.svg)

The left panel scores only the records the model handles alone. The right panel scores the entire test set
after replacing every reviewed prediction with its complete reference code set. Both use the same review
queues at ten-percentage-point intervals. At 100% review, no model-only records remain and the corrected
test set reaches 100% F1 by construction.

| Test records reviewed | Review ranking | Full-code micro F1 on unreviewed records | Full-code micro F1 on the whole test set after correction |
|---:|---|---:|---:|
| 0% | Either method | 86.83% | 86.83% |
| 10% | Full-validation entropy | 88.31% | 89.63% |
| 10% | Decoder + history | 86.77% | 88.04% |
| 50% | Full-validation entropy | 93.77% | 97.12% |
| 50% | Decoder + history | 84.88% | 92.52% |

![Errors caught at each review budget on the frontier internal test set](reference/figures/frontier_test_review.png)

The first-2,000 comparator fits a separate temperature on the first 2,000 validation records from this
frontier run. All rankings use the same test predictions and original record weights.
Of 11,172 wrong code sets, a 20% queue caught 2,783 (24.9%) with entropy and 2,731 (24.4%) with the
learned detector. At 50% review those shares reached 77.4% and 42.7%, respectively. Large groups of
records receive identical scores. For example, 11,635 records share the learned detector’s cutoff at 65% review.

[Error capture (PNG)](reference/figures/frontier_test_review.png) · [SVG](reference/figures/frontier_test_review.svg)

![Predicted and observed full-code-set accuracy on the frontier internal test set](reference/figures/frontier_test_forecast.png)

Observed exact-match accuracy was **85.48%**. The learned detector forecast **84.45%** and the
full-validation entropy method forecast **74.32%**.

[Accuracy forecast (PNG)](reference/figures/frontier_test_forecast.png) · [SVG](reference/figures/frontier_test_forecast.svg)

![Capture of rare-code errors in the 20% internal-test review queue](reference/figures/frontier_test_tail.png)

The learned detector caught **40 of 43** errors involving a code absent from original training and **127
of 151** involving a code seen 1–9 times. Entropy caught **24 of 43** and **81 of 151**, respectively,
at the same 20% review budget.

[Rare-code error capture (PNG)](reference/figures/frontier_test_tail.png) · [SVG](reference/figures/frontier_test_tail.svg) · [Test measurements](reference/frontier_test.json)

## F. Choosing an uncertainty ranking

![Gain in full-code and three-character-block macro F1 after correcting 20% of records](reference/figures/review_macro_gain.png)

What does a 20% review budget buy across the coding vocabulary? Each reference code gets equal
weight, so a rare code contributes as much as a common one. The second marker repeats the calculation
at the broader three-character block. Both markers show the gain in F1 across the **whole cohort**,
assuming reviewers replace each selected prediction with the correct code set. History only gives
the largest gains in Belgium. Boosted gives the largest gains in Copenhagen and on the frontier test.

[Macro F1 gain (PNG)](reference/figures/review_macro_gain.png) · [SVG](reference/figures/review_macro_gain.svg)

![Wrong code sets found per 100 records in successive batches of the review queue](reference/figures/review_batch_yield.png)

How often does a reviewer find an error? Read each row from left to right. In Belgium, history only
finds **85 wrong code sets per 100** in the first tenth of the queue and **82** in the next tenth.
On the frontier test, decoder only finds **44 per 100** in the first tenth and **2** in the next.
The best ranking can change with the available review time.

[Review yield (PNG)](reference/figures/review_batch_yield.png) · [SVG](reference/figures/review_batch_yield.svg)

**For a new archive with a 20% review budget, history only is the first choice to test.** It catches
43.5% of all wrong code sets in Belgium and 43.8% in Copenhagen, the most of the six rankings in each.
The paired intervals for its advantage over full-validation entropy include zero in both archives.
Its confidence also overestimates accuracy in both. [Measurements and method comparison](reference/results.md#comparing-uncertainty-rankings-across-review-goals)

## Metric key and figure source

- **Pooled macro F1:** the unweighted mean of per-label F1 over the pooled validation label support.
- **Chapter macro F1 (A)** uses the first letter of each ICD10h code. Each letter counts once per predicted
  or reference set, and every letter observed in either gets equal weight in the mean F1.
- **Block macro F1 (A00) in the validation overview** collapses each record's predicted and reference codes to their first three characters,
  counting each prefix once per set. It gives equal weight to every block present in the references or predictions.
- **Micro F1:** precision and recall aggregated over full-code predictions.
- **Block micro F1 (A00):** the same calculation after grouping codes by their first three characters.
- **Exact match:** the proportion of records whose complete predicted code set matches the reference set.

The overview figures use the same three metrics. Macro F1 and additional slices remain in the
[full results](publication_results.md) and [reference tables](reference/results.md).
Figures are generated from existing aggregate evidence by [create.py](reference/figures/create.py).

## Frontier council data split

![How each Frontier council member uses the six grouped record pools](reference/figures/frontier_council_split.png)

The three fresh models train on a common 89% plus two of the three 2.5% validation slices.
All three reserve the same 1% for calibration and 2.5% for final evaluation. The figure shows
target fractions of original historical records before synthetic training examples are generated.
[Vector figure](reference/figures/frontier_council_split.svg) · [Training specification](../../runs/publication/frontier_council.toml)
