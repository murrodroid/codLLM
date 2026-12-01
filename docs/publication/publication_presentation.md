# Preliminary results — presentation figure reference

Updated: 2026-12-01. This file collects figures for use in a presentation. It is a figure reference only,
not a slide deck, presentation outline, or script.

## A. Internal validation results

![Preliminary grouped-COD validation results](reference/figures/presentation_validation.png)

[PNG](reference/figures/presentation_validation.png) · [SVG](reference/figures/presentation_validation.svg)

**Caption:** Performance on 75,536 grouped-COD validation records, with all five archives represented.
This shows the COD-only enhanced recipe used for the archive-holdout pilots, rather than a tuning grid.
Validation guided checkpoint selection; final test-set evaluation was disabled, so these are validation results.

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
pretraining, synthetic multi-COD examples, and COD text perturbation. Two of five archive pairs are complete.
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

Temperature is fitted on each model's frozen validation split using the existing pipeline's teacher-forced
next-token NLL fit, with its default first-2,000-row cap. The fitted temperature is then applied to token logits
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

## Metric key and figure source

- **Pooled macro F1:** the unweighted mean of per-label F1 over the pooled validation label support.
- **Chapter macro F1 (A)** uses the first letter of each ICD10h code. Each letter counts once per predicted
  or reference set, and every letter observed in either gets equal weight in the mean F1.
- **Block macro F1 (A00)** collapses each record's predicted and reference codes to their first three characters,
  counting each prefix once per set. It gives equal weight to every block present in the references or predictions.
- **Micro F1:** precision and recall aggregated over full-code predictions.
- **Block micro F1 (A00):** the same calculation after grouping codes by their first three characters.
- **Exact match:** the proportion of records whose complete predicted code set matches the reference set.

The overview figures use the same three metrics. Macro F1 and additional slices remain in the
[full results](publication_results.md) and [reference tables](reference/results.md).
Figures are generated from existing aggregate evidence by [create.py](reference/figures/create.py).
