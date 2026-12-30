# Publication progress

Updated 2026-12-29. **Phase 1 complete**, confirmed by Lucas. **Phase 2 runs complete** across all five archives.

The [Frontier experiment guide](reference/results.md#frontier-experiment-guide) links each comparison to its
population, outcome and limitations.

| Work | Status |
|---|---|
| Internal test after dispute exclusion | [Filtered comparison](reference/results.md#frontier-internal-test-without-disputed-descriptions) completed 29 December. All 27 unfiltered control matrices matched. Of 55,235 remaining records, 90.84% matched before review and 98.37% after simulated perfect correction of the 10% selected by C1b. |
| Frontier council | 3/3 complete by 22 December. [Member validation scores](reference/results.md#frontier-council) use different folds. |
| Council entropy | [Internal test](reference/results.md#council-referral-on-the-shared-internal-test) complete on 31,031 rows. The comparison with B2 uses 508 common rows. |
| B2 and B3 | [Cross-fitted validation](reference/results.md#candidate-ranking-and-expansion) complete on 75,536 rows. [Full B2 internal test](reference/results.md#b2-on-the-full-decoder-test) complete on 76,929 rows. |
| C1b, C1d and B2 source exclusions | Both [hierarchy fits](../../runs/publication/frontier_b2_holdouts.toml) finished 27 December. [Full-city reruns](reference/results.md#full-city-results-with-final-hierarchy-weights) completed 28 December using Copenhagen step 571235 and Amsterdam step 389300. [Interim results](reference/results.md#full-city-results-with-interim-hierarchy-weights) and [disagreement sensitivity](reference/results.md#sensitivity-to-consistent-coding) remain separate. [Procedure](reference/commands.md#archive-excluded-frontier-review). |
| Disputed descriptions excluded | [Filtered review and accuracy curves](reference/results.md#review-after-excluding-disputed-descriptions) completed 28 December on 404,840 Copenhagen and 461,226 Amsterdam records. At 20% review, perfect correction with C1d yielded 91.25% and 82.48% exact match. |
| Frontier decoder trial | 2/2 hierarchy fits complete by 23 December. [Matched validation results](reference/results.md#frontier-decoder-trial). Corrected legal-text replay remains unverified. |
| Frontier hierarchy search | [A1–A3 validation](reference/results.md#frozen-hierarchy-search) complete on 23 December, interactive H100 job `31074089`. |
| Frontier beam and set loss | [Combined fit](publication_ideas.md#combined-beam-ranking-and-set-likelihood) started as LSF `31074980`. Continuation `31105046` pending on 25 December at 14:04 CET. Separate from the city exclusions. |
| Exploratory curves | 20/20 complete: 7 floor, 7 synthesis, 6 pretraining-dose runs. |
| Phase 0 | Data/split audits and HPC smoke completed. |
| Phase 1: COD-only, patience 10 | 8/8 complete; last finished 17 September. |
| Phase 1: COD-only, patience 20 | 8/8 complete; last finished 28 September. |
| Phase 1: COD+age+sex, patience 10 | 8/8 complete; last finished 12 October. |
| Phase 1: COD+age+sex, patience 20 | 8/8 complete; last finished 17 October, 19:53 CEST. |
| Checkpoint consistency | All eight continuation windows recovered for each input setting. |
| Paired prediction uncertainty | Completed 20 October on interactive A100 job `29760834`: 32 selected models, 144 paired comparisons, 10,000 Bayesian and 10,000 ordinary group-bootstrap draws per model; six reported metrics plus macro-support sensitivity. |
| Phase 2a: Copenhagen/Belgium pilots | 4/4 complete. Initial LSF `29760677[1-4]`, patience 20 / max 120; selected validation and full-holdout exports recovered on 25 October. |
| Phase 2b: remaining source folds | 6/6 complete. Initial H100 array `29834986[1-6]`. Amsterdam and Madrid finished in October. Ipswich plain finished 1 December and enhanced on 2 December after resuming under `30503375[5-6]`. |
| Phase 3 onward | No results recorded. |

On 10 December LSF showed no active jobs. All six Phase 2b state directories had training and final-evaluation
completion markers and no pending resume request. Each selected checkpoint had saved weights, validation predictions
and full-holdout predictions. [Per-run scores and epochs](reference/results.md#phase-2b-results) ·
[Five-archive comparison](publication_results.md#phase-2--all-five-held-out-archives).

Remaining-fold array mapping: `[1]` enhanced Amsterdam, `[2]` plain Amsterdam, `[3]` enhanced Madrid,
`[4]` plain Madrid, `[5]` enhanced Ipswich, `[6]` plain Ipswich. All six data caches were built before submission.
Pilot completion markers and unchanged contract checksums were verified, with matching original partitions
within each pilot pair. The new recipes retain COD-only input and seed 777.

Pilot array mapping: [`[1]` selected Copenhagen](https://wandb.ai/codllmdev/codllm/runs/oen5w7vh),
[`[2]` plain Copenhagen](https://wandb.ai/codllmdev/codllm/runs/ymfxna72),
[`[3]` selected Belgium](https://wandb.ai/codllmdev/codllm/runs/2k7usqru),
[`[4]` plain Belgium](https://wandb.ai/codllmdev/codllm/runs/xq7n4zto).
Elements `[2]` and `[3]` initially exited before training during concurrent
shared-environment setup; only these two were requeued under the same IDs. Recipe settings were unchanged.
Elements `[1]`, `[3]`, and `[4]` subsequently resumed once for wall time under `29768821[1]`,
`29780694[3]`, and `29768824[4]`, respectively.

## Phase 2a results

Full held-out archives at the internal-validation macro-F1-selected checkpoint; scores below are fractions.
Verified on HPC on 25 October: completion markers, checkpoint weights, and selected validation/full-holdout
exports; no resume requests remain. W&B status was not independently queried.

| Holdout | Arm | Best / stop epoch | Validation macro F1 | Holdout reference macro F1 | Holdout micro F1 | Holdout block micro F1 (A00) |
|---|---|---:|---:|---:|---:|---:|
| Belgium | [Plain](https://wandb.ai/codllmdev/codllm/runs/xq7n4zto) | 69 / 89 | 0.651610 | 0.245853 | 0.582603 | 0.690893 |
| Belgium | [Enhanced](https://wandb.ai/codllmdev/codllm/runs/2k7usqru) | 69 / 89 | 0.643120 | 0.292199 | 0.657805 | 0.767422 |
| Copenhagen | [Plain](https://wandb.ai/codllmdev/codllm/runs/ymfxna72) | 79 / 99 | 0.632308 | 0.516816 | 0.583768 | 0.724072 |
| Copenhagen | [Enhanced](https://wandb.ai/codllmdev/codllm/runs/oen5w7vh) | 77 / 97 | 0.625416 | 0.553007 | 0.640489 | 0.756700 |

All four stopped at best epoch + 20, below the 120-epoch ceiling. [Holdout comparisons and
figure](publication_results.md#phase-2--belgium-and-copenhagen-pilots); [completion times, intervals, and slice
tables](reference/results.md#phase-2-pilot-results).

## Phase 1 results

Grouped-COD validation, seed 777; test evaluation disabled. Each row reports one macro-F1-selected
checkpoint. Continuations resume their parent's best checkpoint without repeating pretraining.
All 16 continuations stopped at best epoch + 20, before the unchanged 120-epoch ceiling.

Equal-source reference macro F1 is `pub_v1_source_mean_macro_f1_ref`.
Checkpoint selection uses pooled `macro_f1`. These are validation results, not source-held-out results.

### COD-only, patience 20

Verified against HPC and W&B on 5 October.

| Floor | Synthesis | Pretrain epochs | Best epoch | Stopped at epoch | Macro F1 | Micro F1 | Equal-source reference macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](https://wandb.ai/codllmdev/codllm/runs/c9fec67e2ecf4e8085fa82f84723f408) | .30 | 4 | 70 | 90 | 0.593941 | 0.910057 | 0.702627 |
| [0](https://wandb.ai/codllmdev/codllm/runs/fd1a4c7714ad476f952a9ef75ddb0021) | .30 | 48 | 89 | 109 | 0.597734 | 0.892177 | 0.701027 |
| [0](https://wandb.ai/codllmdev/codllm/runs/515792acbfed43be993f85f82eb13f91) | .60 | 4 | 83 | 103 | 0.595371 | 0.895525 | 0.697404 |
| [0](https://wandb.ai/codllmdev/codllm/runs/0e4a8c648c974c1ea1ef48847c0fd6d3) | .60 | 48 | 57 | 77 | 0.592092 | 0.895769 | 0.711639 |
| [450](https://wandb.ai/codllmdev/codllm/runs/3f52710979ac46d099984ccc578724af) | .30 | 4 | 60 | 80 | 0.580265 | 0.902555 | 0.695257 |
| [450](https://wandb.ai/codllmdev/codllm/runs/63b5465c4d8244e5a3f51c1d92f78de7) | .30 | 48 | 78 | 98 | 0.575179 | 0.891374 | 0.686982 |
| [450](https://wandb.ai/codllmdev/codllm/runs/732fc79a61564f0b9cc1264b675d5727) | .60 | 4 | 79 | 99 | 0.585678 | 0.887966 | 0.704681 |
| [450](https://wandb.ai/codllmdev/codllm/runs/3cf6ecc34f254de0b43a029d5a15b473) | .60 | 48 | 76 | 96 | 0.587967 | 0.892903 | 0.706692 |

### COD+age+sex, patience 20

Verified on HPC on 19 October: completion markers, saved weights, and prediction exports exist;
no resume requests remain. W&B status was not independently queried.

| Floor | Synthesis | Pretrain epochs | Best epoch | Stopped at epoch | Macro F1 | Micro F1 | Equal-source reference macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [0](https://wandb.ai/codllmdev/codllm/runs/71f254d6dc3b41c48edde22997c3e0a6) | .30 | 4 | 66 | 86 | 0.598531 | 0.895114 | 0.702160 |
| [0](https://wandb.ai/codllmdev/codllm/runs/057bc431939b4fc3b00d198ea28248ef) | .30 | 48 | 57 | 77 | 0.597307 | 0.903982 | 0.710900 |
| [0](https://wandb.ai/codllmdev/codllm/runs/93e827e228964114bc68e397f87c481d) | .60 | 4 | 70 | 90 | 0.589545 | 0.895687 | 0.705274 |
| [0](https://wandb.ai/codllmdev/codllm/runs/fb162d347fa54aeeb8a97870bc28b0c5) | .60 | 48 | 61 | 81 | 0.591692 | 0.868511 | 0.716040 |
| [450](https://wandb.ai/codllmdev/codllm/runs/1cf920de8bd046b491880b6d287fef69) | .30 | 4 | 41 | 61 | 0.570964 | 0.884850 | 0.690118 |
| [450](https://wandb.ai/codllmdev/codllm/runs/37b977ac5a7d4ddcbf3e21ae33540b3b) | .30 | 48 | 52 | 72 | 0.574810 | 0.883142 | 0.702997 |
| [450](https://wandb.ai/codllmdev/codllm/runs/309672e55ac54afd8cf60ab4b40b918a) | .60 | 4 | 54 | 74 | 0.576963 | 0.885845 | 0.706766 |
| [450](https://wandb.ai/codllmdev/codllm/runs/fe3073f8875848739f8b473cdb605214) | .60 | 48 | 79 | 99 | 0.584081 | 0.884893 | 0.712204 |

[Earlier results, completion times, and consistency summaries](reference/results.md).
The [decision log](publication_decisions.md) records selection separately from run completion.

## Paired comparison intervals

[Interval tables and methods](reference/paired_intervals.md) retain the full comparison inventory;
[updated plots](publication_results.md#paired-uncertainty) show Bayesian and ordinary-bootstrap
intervals. All 32 selected point scores were reproduced from checksum-verified validation predictions.
Six continuations retained identical parent predictions and have exactly zero paired differences.
The analysis does not include training-seed uncertainty, validation-selection correction, or
multiplicity adjustment. The legacy row-split curves lack the original paired artifacts needed for intervals.
