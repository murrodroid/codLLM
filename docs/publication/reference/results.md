# Result reference

[Current progress and patience-20 scores](../publication_progress.md).

All results use seed 777. The three legacy curves used row splits and COD+age+sex input.
Their floor and pretraining tables retain provisional W&B history-peak provenance;
synthesis uses selected-checkpoint scores. They are separate from the grouped-COD campaigns.
No separate scores were recovered for the two `screening_controls.toml` cells.

The patience-10 tables report one selected checkpoint per row. Consistency tables show percentages
and descriptive checkpoint SD in percentage points. Full statistics can be regenerated from the
two aggregate inputs using the [documented commands](commands.md#checkpoint-consistency).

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
