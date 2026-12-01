# Implementation plan for archive uncertainty

Implement the [correctness estimator design](../specs/2026-12-01-correctness-estimator-design.md) and give it a matched baseline. Keep the two enhanced pilot coders frozen. The unit of review is an original record.

## 1. Improve the existing temperature baseline

- Replace prefix sampling in `uncertainty/calibration.py` with full eligible validation by default. Keep a seeded, reproducible representative cap for explicitly budgeted runs. Report records, tokens, source representation, and token-level loss before and after the fit.
- Retain one positive temperature fitted to teacher-forced validation token likelihood. Batch the work, bound memory independently of validation size, and exclude padding from the objective. Exact repeated inputs with identical references may share work when their original multiplicity is retained.
- In `uncertainty/signals.py`, implement batched greedy scoring at multiple temperatures from one generation with a caller-provided source and target length. Keep all five signals, directions, special-token handling and the existing per-record interface. Wire the training callback through the shared scorer. Preserve existing meaning of literal accuracy and set exact match.
- Test coverage of the entire validation population, explicit caps on source-sorted data, padding, a final short batch, raw versus calibrated scores, unchanged emitted text, and failure handling. Keep private prediction rows local to the run.

## 2. Fit the correctness estimator

- Under `src/codllm/uncertainty/`, build one index of distinct normalized phrases and observed code sets from the frozen original training manifest. Use character TF–IDF, up to eight other phrases, and similarity-weighted support. Exercise exact-query exclusion, tied neighbors, missing evidence and multi-cause omissions.
- Build decoder and historical evidence from information available at inference. Keep every emitted token, including invalid codes, when computing the exact-set target. Split the detector's validation data by connected COD/source-record groups into 60/20/20 fit, probability calibration and threshold-development partitions. Fit decoder-only, history-only, combined logistic models and a shallow boosted challenger.
- Persist a private, versioned estimator with its history index, feature definitions, fitted transforms and generation identity. Verify save/load predictions, incompatible identities, disjoint groups, missing outcomes and rare predictions.

## 3. Integrate and compare

- Add an optional correctness model to the normal seq2seq inference entrypoint. A single generation supplies both the raw predictions and the features for `p_exact_correct`. Preserve existing inference callers.
- Add an offline frozen-pilot command under `experiments/`. Verify the original manifests and checkpoint, build calibration on internal data, and score validation and holdout with matched decoding. Expand any exact-input memoization back to original rows. Keep model fitting independent of holdout outcomes.
- For each method measure the fraction of all errors caught at 20% and 50% review and accuracy among accepted records. Report donor-selected threshold performance, per-archive probability forecasts, Brier score, coverage of rare codes, and paired connected-group uncertainty. Record input and output identities with the results.
- Exercise both paths locally on synthetic fixtures, then on DTU under `/work3/s234805/codllm-node`. Use a private, revision-specific source snapshot and the original frozen checkpoints. Keep per-record artifacts there. Compare measured results on the same cohort and document its size.
- Generate PNG and SVG figures for error capture across the entire review-budget curve and the predicted versus observed exact-match accuracy of each archive. Build both from the matched aggregate ledger.

## Verification

Run the focused uncertainty, inference and publication tests, then the broader project suite and lint on changed files. Verify a real frozen-checkpoint run produces finite calibrated scores, identical emissions for compared methods, complete UID accounting and reloadable confidence predictions. Confirm all interactive LSF allocations have ended.
