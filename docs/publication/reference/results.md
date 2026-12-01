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
recovery. The approved pretraining ceiling is 48 epochs; it is not used as a substitute for measured compute. The
five-source aggregate remains unavailable until the other three archive pairs are completed.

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
ordinary-bootstrap sensitivity. Checkpoints were selected using internal validation only. Two of five archive pairs
are complete; this is not the five-source aggregate or a recipe-selection decision.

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
