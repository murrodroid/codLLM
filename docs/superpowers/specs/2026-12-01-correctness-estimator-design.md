# Predicting whether a codLLM code set is correct

Research and proposed first experiment, 1 December 2026.

## What the model predicts

For each COD string and the code set emitted by a frozen codLLM checkpoint, estimate the probability that
the **entire unordered set of full ICD10h codes** agrees with the archive reference. A missing second cause
or an extra code makes the target zero. Swapping the order of two correct codes preserves the target.
Score the raw emission using the publication separator and stripped nonempty tokens. For example, emitting
`A00.000 | junk` against `A00.000` counts as an error. The inference table already preserves the raw
text and flags invalid tokens even when its cleaned label contains only the valid code.
The estimated probability ranks records for review. Its average across original rows also gives a forecast
of archive exact-match accuracy, whose error we can measure on a held-out archive. [Inference parser](../../../src/codllm/inference/decoding.py)

I recommend a small supervised model combining decoder scores with evidence from similarly worded
historical training records. Dong et al. learned confidence for structured seq2seq answers from multiple
signals using boosted trees. Jiang et al. measured agreement between a classifier and its labeled
neighborhood, and Gasparin and Detommaso used distance to training examples in language-model calibration.
Character-based retrieval over historical ICD10h phrases is our proposed adaptation. Its contribution needs
a direct comparison against a detector trained on the same examples using decoder scores alone.
[Structured-output confidence](https://aclanthology.org/P18-1069/) ·
[Trust Score](https://proceedings.neurips.cc/paper/2018/hash/7180cffd6a8e829dacfc2a31b3f72ece-Abstract.html) ·
[Distance-aware calibration](https://aclanthology.org/2024.findings-emnlp.725/)

The implementation indexes normalized **processed model-input COD** on both sides of retrieval. Two
archival spellings that preprocessing collapses therefore share one index entry and are excluded together
when that entry matches the query. The publication's seen/unseen wording slices retain the frozen archival
COD keys.

## What the pilot artifacts support

Each enhanced pilot has its own checkpoint, original historical training manifest, internal validation
manifest and full archive holdout. The internal validation set also guided checkpoint selection.
The table gives original selected-prediction accuracies and natural holdout exposure.

| Enhanced checkpoint | Internal validation rows | Validation exact match | Holdout rows | Holdout exact match | Holdout rows whose normalized COD occurs in original training |
|---|---:|---:|---:|---:|---:|
| Belgium excluded | 74,117 | 96.05% | 42,037 | 61.64% | 7,662 (18.2%) |
| Copenhagen excluded | 50,505 | 86.49% | 501,855 | 64.20% | 271,816 (54.2%) |

Grouped internal validation has zero exact normalized-COD matches to original historical training by
construction. Its errors can teach a detector about **near matches**. Learning the value of an **exact**
historical match on a new archive requires other development examples with that exposure. Forecasting
96% accuracy for a register where only 62% of answers are right would be a serious failure even if the
review ordering improved. [Validation ledger](../../publication/reference/validation_uncertainty.json) ·
[Holdout results and exposure](../../publication/reference/results.md#historical-novelty-natural-multi-cod-and-frequency-slices)

The existing estimator fits one temperature to the decoder's probability of reference tokens, using up to
the first 2,000 internal validation rows. It then ranks greedily generated answers using individual
token-score summaries. The proposed detector instead has a record-level training outcome. The following
counts come from comparing the regenerated outputs in the fingerprinted holdout score files with their
frozen references. The 20% ceiling is the number of review slots divided by the number of wrong rows,
capped at 100%. It assumes the reviewer could identify any individual error in advance.
[Temperature fitting](../../../src/codllm/uncertainty/calibration.py) · [Holdout score ledger](../../publication/reference/holdout_uncertainty.json)

| Held-out archive | Wrong records | Records reviewed at 20% | Errors caught by entropy at 20% | Maximum possible at 20% | Errors caught by entropy at 50% |
|---|---:|---:|---:|---:|---:|
| Belgium | 16,124 | 8,408 | 38.4% | 52.1% | 73.6% |
| Copenhagen | 179,686 | 100,371 | 41.5% | 55.9% | 63.2% |

Both archives have enough review slots at 50% to catch every error in principle. A text-only detector
gives identical scores to identical model inputs with the same output, including when their reference
codes differ. For a tighter retrospective benchmark, rank distinct model inputs by their observed error
fraction and compute expected capture with random ordering inside ties. This uses the archive's answers
solely to measure headroom.

The private pilot validation Parquets contain the regenerated prediction, row UID, token count and five
decoder scores at temperature 1. The published holdout score Parquets contain scores after temperature
scaling. The validation writer also used batched generation with `max_length`; the holdout writer used
per-distinct-input generation with `max_new_tokens`. The stored scalar summaries cannot in general be
converted between temperatures. Use the existing validation cache for a CPU-only development fit. For the
archive comparison, pin one decoding and scoring implementation and produce matched features. Reuse an
existing shard only when its checkpoint, generation policy, precision, feature definitions and output
identities match. Raw and legacy temperature-scaled scores can be collected from a single generation.
[Validation evidence](../../publication/reference/validation_uncertainty.json) ·
[Token scoring](../../../src/codllm/uncertainty/signals.py) ·
[Holdout evidence](../../publication/reference/holdout_uncertainty.json)

## Features for the first fit

| Input to the detector | Representation |
|---|---|
| Decoder evidence | Sum, mean and minimum selected-token log-probability, mean and first-token entropy, usable generated-token count, predicted code count, and an empty or malformed-output indicator. Use raw scores consistently for the learned detector. Handle empty-output sentinels through an indicator and finite neutral feature values. |
| Historical phrase similarity | Fit character TF–IDF with 2–5 character n-grams on distinct normalized COD strings in that checkpoint's `original_train`. Retrieve up to eight distinct **other** phrases by cosine similarity, using the same exclusion of the query string in development and deployment. Use the closest similarity and the number of positive-similarity neighbors. Eight is an initial engineering choice. |
| Historical support for the output | For each neighboring phrase, retain the observed distribution of complete code sets across its training rows. Weight its distribution by its cosine similarity divided by the sum of positive similarities. Derive support for the predicted set, the least-supported predicted code and the strongest neighboring code omitted by the prediction. Use zero support plus a missing-evidence indicator for an empty neighborhood. |
| Historical frequency | Use the least frequent predicted code's original training count on a log scale and an indicator for a predicted code with zero historical examples. Both are available before the historian supplies a reference. |

For example, if nearby records repeatedly name *two* causes and codLLM confidently emits only one,
the support for the omitted code can raise the estimated error risk. The same phrase occurring 500 times
must not occupy all eight neighbor positions. Query in bounded batches, use deterministic ties, and
preserve punctuation and diacritics through the project's COD normalization. Track exact historical matches
separately for evaluation. An optional later detector could learn from exact-match agreement or a frozen
multilingual encoder once genuine archive-transfer development data are available.
[Baseline vectorizer](../../../src/codllm/evaluation/baselines.py) ·
[COD normalization](../../../src/codllm/evaluation/provenance.py) ·
[Historical exposure inventory](../../../src/codllm/evaluation/reference.py)

## Fitting and testing

1. **Construct targets from the same decode that produced the features.** Verify the checkpoint, training
   contract and manifest digests, score shard and one-to-one row identities. Expand repeated inputs back
   to original rows before comparing each emitted set with its own reference. The generic uncertainty
   writer's `correct` field uses literal string equality, while its `exact_match` field uses set equality.
   The older validation writer used `correct` for set equality. Recompute the target explicitly and check
   it. Keep gold labels and fields such as `historically_unseen_targets` in the evaluation table, outside
   the detector's feature allowlist. [Scoring implementation](../../../src/codllm/uncertainty/end_of_training.py) ·
   [Prediction export](../../../src/codllm/evaluation/scoring.py)
2. **Fit separately for each frozen pilot checkpoint.** Build its retrieval index exclusively from its
   original historical training manifest. Within its internal validation set, split connected normalized-COD
   and source-record groups into detector fitting, calibration and operating-threshold development partitions.
   Aim for 60/20/20% of original records with seed 777, balancing source representation while keeping groups
   whole. Report rows, groups and errors per source. Standardize the numeric features on the fitting partition.
   Fit regularized logistic regression with log loss and natural record weights. Fit sigmoid recalibration
   on the calibration partition. Keep all fitted transforms identical between development and inference.
   [Connected groups](../../../src/codllm/evaluation/splitting.py) ·
   [Separate calibration data](https://scikit-learn.org/stable/modules/calibration.html)
3. **Run a matched comparison.** Compare published temperature-scaled mean-token entropy, decoder-only
   logistic regression, history-only logistic regression and combined logistic regression on identical
   predictions. A shallow histogram gradient-boosted classifier using the combined features is the nonlinear challenger. Choose
   any hyperparameters within the fitting partition by group-disjoint cross-validation. Disable automatic
   random-row early stopping. For archive accuracy, compare the mean estimated probability with the
   development accuracy and with Average Thresholded Confidence. The latter chooses a confidence cutoff
   on labeled calibration records so the fraction above it matches their observed accuracy, then carries
   that cutoff to the new archive. This is a separate cutoff from the review-budget threshold.
   [Estimating accuracy under distribution shift](https://arxiv.org/abs/2201.04234)
4. **Evaluate archive transfer.** Report errors caught at 20% and 50% review, error rate and coverage at
   a donor-selected fixed probability threshold, Brier score, and mean predicted versus observed exact
   accuracy. The primary metric is the fraction of all wrong code sets found at 20% review. For a fixed
   operating threshold, use the cutoff that comes closest to 20% review from below on the threshold
   development partition, reviewing all rows strictly below it. Freeze it and report actual archive coverage.
   Use the existing stable-tie record ranking at fixed budgets and also report expected capture under random
   ordering within a boundary tie. A random queue catches 20% of errors in expectation at 20% review.
   Compare methods on matched predictions, using shared Bayesian group weights on connected COD/source-record
   groups within each archive and recomputing the budget and metrics on each draw. These intervals describe
   uncertainty within that archive. Report capture among all wrong rows with a reference code seen zero
   or 1–9 times in original training, for natural multi-cause rows, and for seen/unseen wording, with counts.
   Preserve natural phrase overlap in the archive result. Also report the subset whose normalized COD is
   absent from both original training and detector development. The inspected pilots are exploratory.
5. **Reserve a prospective transfer study for follow-up.** The first implementation covers the two
   frozen pilots and requires feature generation and CPU fitting. A later strict design uses a coder trained
   on three archives, a fourth archive for detector development, and a fifth for evaluation. The evaluation
   archive must be absent from every upstream coder and retrieval index used to develop that detector.
   Another option is to learn from the existing leave-one-archive-out runs and evaluate on an additional
   archive absent from all of them. Simply training on the Copenhagen-excluded model's errors and testing
   on Belgium would expose Belgian records through that model's training. Kamath et al. found that errors
   from a known shifted domain helped a correctness model transfer to a different domain in QA. The
   five-archive codLLM panel can test that hypothesis. [Selective QA under domain shift](https://aclanthology.org/2020.acl-main.503/)

## Integration after the offline comparison

Place the offline experiment beside the existing publication uncertainty runner. Share one feature
extractor between fitting and inference under `src/codllm/uncertainty/`. Expose optional scoring through
`run_inference` so one generation supplies `prediction_raw_text` and its probability `p_exact_correct`. Bind the
detector to the coder checkpoint, tokenizer and decoding settings, training manifest, retrieval index,
feature schema and calibration version. Historical phrases, the index and per-record feature files stay
on approved private storage. Portable outputs are aggregate measurements.

Before integration, verify order-independent targets, repeated inputs with different gold sets, empty and
partially invalid outputs, exclusion of the target archive from the index, retrieval with no matches, and
agreement between offline and inference-time features on synthetic CPU fixtures. Judge the historical
features by the extra errors found over entropy and decoder-only regression at the same review cost.
Judge the archive forecast by its absolute percentage-point error against observed exact match. Report
the two outcomes separately for each archive.
