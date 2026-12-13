# Publication decisions

Updated: 2026-12-13. Dates marked “recorded” refer to the existing documentation, not a recovered approval date.

## Decisions made

| Date | Decision |
|---|---|
| Recorded 2026-09-06 | Study historical coding across new descriptions and archives; choose a venue after the study, without a deadline-driven scope. |
| Recorded 2026-09-06 | Keep full ICD10h pretraining targets. Category-only/A00-only pretraining was rejected. Retain both 4- and 48-epoch doses. |
| Recorded 2026-09-06 | Separate row, grouped-COD, source-held-out, and external evaluation. Use COD-only as the primary portable input and exclude the English historical reference from the historical source pool. |
| Recorded 2026-09-06 | Treat the Belgian dataset as Flemish/Belgian Dutch (`nl`), like Amsterdam; their transfer is between sources, not languages. |
| Recorded 2026-09-06 | Estimate seed sensitivity on a fixed reduced cohort, with full convergence. Compare 25% and 40% before choosing the fraction. |
| 2026-09-16 | Continue all eight COD-only cells from their best checkpoints with patience 20. Keep the original 120-epoch ceiling and LR schedule; 160 epochs was rejected. Preserve the parents. |
| 2026-10-05 | Use ten completed epochs B-9 through B for checkpoint consistency, anchored to the actual macro-F1-selected checkpoint. This replaced the final-ten-epoch proposal. |
| 2026-10-05 | Repeat all eight cells with COD+age+sex as fresh patience-10 runs; submitted that day. Keep COD-only grouping and the original recipe. Synthetic records retain their first constituent's age/sex. |
| 2026-10-13 | Continue all eight completed metadata cells with patience 20, the original 120-epoch ceiling and LR schedule, isolated outputs, and fresh W&B IDs. |
| 2026-10-19 | Lucas confirmed Phase 1 complete. This closes the phase; no final recipe selection was supplied. |
| 2026-10-19 | Phase 2 compares plain fine-tuning against a Phase 1-selected enhanced recipe on held-out archives. This supersedes short-versus-long pretraining as the primary Phase 2 contrast; it does not choose the enhanced recipe or approve submission. |
| 2026-10-19 | Keep publication documentation focused on the plan, factual progress, and decisions. Remove unsolicited speculative interpretation and duplicate narratives. |
| 2026-10-20 | Lucas requested launch of the four Copenhagen/Belgium pilots and confirmed the displayed recipe with patience 20 instead of 10: enhanced floor 0 / synthesis .30 / pretraining 48; both arms COD-only, seed 777, max 120 and original cosine schedule. Plain arm disables the declared enhancements. This approves the pilot recipe, not a claim that it is the overall Phase 1 winner or permission to submit the remaining six jobs. |
| 2026-10-20 | Lucas requested frozen training-label coverage, paired bootstrap intervals for existing comparisons and plots, and execution through an interactive A100 node with explicit disconnection. This authorizes analysis of existing artifacts, not additional training, test-based recipe selection, or scientific phase-gate approval. |

On 2026-10-28, Lucas requested launch of the remaining six Phase 2 dataset-holdout runs: plain and enhanced
models for Amsterdam, Madrid, and Ipswich. This authorizes the unchanged pilot recipe and stopping policy
across the remaining folds; it does not select an overall winner or authorize later phases.

On 2026-12-13, Lucas named the published seed-777 grouped-COD checkpoint **codLLM Frontier v1**.
Its run ID is `cod-p20/floor-0_synthetic-0.3_pretrain-48` and its selected weights are `checkpoint-808832`.
Use this name when citing the internal-test results. Identify archive-excluded fits by their held-out
archive and council repeats by training seed. The [frozen evaluation ledger](reference/frontier_test.json)
records the checkpoint SHA-256.

The three **frontier-council** members each start from FLAN-T5-base and repeat masterlist
pretraining and historical fine-tuning with the Frontier recipe. Their training seeds are
777, 778 and 779. The [training spec](../../runs/publication/frontier_council.toml) uses
patience 20 from the start. All members reserve the same grouped final test (2.5%) and
calibration (1%). Each validates on a different 2.5% and trains on the remaining 94%.
Percentages target original rows. Whole linked groups stay together, and augmentation
uses only that member’s training pool. Frontier v1 remains a separately trained reference.

## Decisions pending

| When | Choice |
|---|---|
| Before interpreting Phase 2 comparisons | Finalize any practical near-tie margin and minimum transfer-support rule; none has been approved. Do not claim equivalence or filter support retrospectively to favor an arm. |
| After the five-source panel | Freeze the winning recipe and later comparator; explicitly migrate later-phase TOMLs, which still inherit the previous 4-/48-epoch candidate pair. |
| Before Phase 3 ablations | Confirm the two source folds; the existing specification uses Copenhagen and Belgium. |
| After reduced-cohort calibration | Choose 25% or 40% for seed studies. The current 25% TOML value is provisional. |
| Before final evaluation | Freeze the checkpoint, decoding/calibration, baseline settings, and external data/label mapping. |

Record each resolved choice here once. Runtime approvals use `publication.approve` only after Lucas's decision;
candidate, Phase 2 comparison/launch recipe, language-curation, or reduced-protocol edits invalidate affected approvals.
