# Publication ideas

This working document tracks exploratory ideas for codLLM, their progress, and their observed results. When an idea succeeds in a matched evaluation, record the evidence and the decision about incorporating it into the [publication plan](publication_plan.md) or [results](publication_results.md).

## Hierarchical ICD10h decoding

**Question.** Does predicting each level of an ICD10h code improve full-code set accuracy? Does weighting early decisions reduce broad-category errors while retaining fine-code accuracy?

**Progress, 13 December 2026.** Implemented legal-text decoding for existing checkpoints and a trainable four-level decoder with optional depth weighting. The implementation and experiment settings are in the [separate plan](../superpowers/plans/2026-12-13-icd10h-hierarchy-decoder.md).

**Engineering results.** Both codecs encoded and decoded all 14,088 distinct codes in the 2024 masterlist exactly, tested in 3,522 shuffled four-code targets. The hierarchy uses 26,710 node tokens and one separator. A CPU check with pretrained FLAN-T5-small, the full vocabulary, and a synthetic description produced finite weighted loss and gradients and generated a masterlist-valid prediction. Tiny random-model tests exercised training, checkpoint resume, and frozen validation. These checks measure implementation correctness.

**Study results.** A separator-token bug invalidated the first legal-text run as a control for the effect of output legality. The corrected decoder passed a targeted checkpoint replay. Full validation scores for the correction and the comparison of the two trained hierarchy decoders are pending.

**Frontier trial, 13 December 2026.** The ordinary-decoding baseline is the completed seed-777 COD-only Frontier model,
checkpoint 808832. Its grouped-COD validation exact match was 0.87574 and sample F1 was 0.88714. The trial uses
these saved scores for the baseline. LSF job `30760040` completed legal-text evaluation with the same weights on
the frozen validation rows. The two fresh hierarchy fits use level weights of `[1, 1, 1, 1]` and
`[1.5, 1.25, 1, 1]`, with the same 48-epoch masterlist pretraining, 120-epoch fine-tuning ceiling and patience 20.
The historical baseline reached patience 20 through a continuation from its patience-10 parent.
LSF accepted the equal-weight fit as `30760033[1]` and the early-weighted fit as `30760033[2]` at 18:20 Copenhagen time. Both were pending in `gpuh100` at verification.
[Original aggregate ledger](reference/paired_bootstrap.json) · [Trial specification](../../runs/publication/frontier_decoder_trial.toml)

**Original legal-text implementation (job 30760040, superseded).** All 75,536 rows matched on row ID, source, record ID, COD hash, language, and target codes.

| Metric | Ordinary | Legal text |
|---|---:|---:|
| Full-code set exact match | 87.574% | 83.911% |
| Sample F1 | 88.714% | 87.190% |
| Micro F1 | 89.218% | 86.834% |
| Exact match, single-code targets (64,089 rows) | 87.583% | 87.602% |
| Exact match, multi-code targets (11,447 rows) | 87.525% | 63.248% |

The predicted code set changed on 3,177 rows. Legal-text decoding corrected 23 and lost 2,790 previously exact predictions.
Of those losses, 2,784 had multi-code targets. On 1,929 losses the new prediction was a strict subset of the gold set.
Micro precision fell from 89.08% to 87.95%, and micro recall from 89.35% to 85.75%.

**Boundary audit and correction, 13 December 2026.** FLAN can encode the end of one code and its separator together, for example as the single token `1,`. The original grammar admitted an alternative spelling but excluded the tokenizer's ordinary path for 3,197 of 11,447 multi-code validation targets. It admitted every single-code target. The original round-trip test had checked that a legal spelling existed, which missed the exclusion of the spelling learned during training.

On a seeded sample of 64 multi-code rows chosen from the 2,784 losses (seed 777), ordinary CPU decoding reproduced all 64 exact predictions. The original mask excluded the reproduced token path on 62. The corrected legal-text grammar compiles a code in its final and separator-followed contexts. It admitted the tokenizer's ordinary path for every frozen validation target and recovered exact predictions on all 64 sampled rows with the same weights. This sample estimates recovery only among selected failures. A full corrected replay is needed to estimate overall accuracy or precision. The separately trained hierarchy models use the explicit `<ICD:SEP>` action, and their grammar excludes legacy digit-comma tokens.

### Early-weighted checkpoint during masterlist pretraining, 13 December 2026

At epoch 4, checkpoint 4580 matched the complete target on 1 of 75,536 historical validation records. With the gold prefix supplied at each step, the checkpoint's generation constraint admitted every validation target through termination within the 43-token budget. In a separate seeded CPU replay on 128 multi-code validation records, the model recovered none of the 271 target code assignments. It predicted too few distinct codes on 78 records. At the chapter level it recovered 57 of 233 target chapter assignments. Each distinct chapter within a record counted once. These observations locate errors in the model's choices even when the target path is available. The checkpoint predates historical fine-tuning and cannot establish the effect of depth weighting.

### Rationale and training objective

Historical descriptions assigned different ICD10h codes can share a three-character category. For example, every training record assigned a descendant of `A00` supplies evidence for choosing `A00` after `A`, even when the exact descendant is rare. The decoder represents each code as a path through four prefix levels, such as `A → A00 → A00.0 → A00.000`. The encoder reads the original description. At generation time, choosing a wrong prefix excludes the correct descendant from that path. This motivates testing whether giving early decisions greater weight reduces broad-category errors. Greater weight at the early levels also reduces the relative contribution of fine distinctions, so the effect on exact coding is an empirical question.

For description $x_i$, let $y_{it}$ be the target action at step $t$. During training the decoder receives the gold prefix $y_{i,<t}$. The masterlist determines the set of legal next actions $A_{it}$, including a separator or end-of-sequence action at assignable endpoints. If $z_{it}(a)$ is the decoder logit for action $a$, the conditional probability of the target is

$$
p_{it} =
\frac{\exp z_{it}(y_{it})}
     {\sum_{a\in A_{it}} \exp z_{it}(a)}.
$$

Let $D$ contain the non-padding positions in a minibatch at which at least two actions are legal. For a target node at depth $d$, set $w_{it}=w_d$. A separator or end-of-sequence action has weight one. Depth starts again at the first level of each code in a multi-code record. The implemented loss is

$$
\mathcal L =
-\frac{\sum_{(i,t)\in D} w_{it}\log p_{it}}
       {\sum_{(i,t)\in D} w_{it}}.
$$

A forced transition has probability one and is excluded from both sums. A batch with no branching decisions contributes zero loss. Equal weights give mean cross-entropy over branching decisions. With the illustrative weights $(1.5, 1.25, 1, 1)$, assigning the same probability to the correct first-level and final-level actions gives the first decision 1.5 times the contribution of the final decision in that batch. The weights encode the relative importance assigned to each prefix level during training. [Loss implementation](../../src/codllm/labels/hierarchy.py)

### Relation to OccCANINE and interpretation of results

Dahl, Johansen, and Vedel studied a related problem in historical occupational coding. Their OccCANINE loss matches target HISCO codes to predicted blocks irrespective of code order and penalizes surplus blocks. They also train a flat multi-label classifier alongside the sequential decoder. On their test set, five-digit F1 was 0.963 for sequential decoding and 0.968 for flat decoding. Their study motivates accounting for records with several valid codes. In codLLM, the proposed weighting concerns decisions *within* each ICD10h code. The implemented objective conditions on the supplied order of codes, so the ordering policy must be held fixed when comparing depth weights. [OccCANINE, Table 2 and Appendices L–M](https://arxiv.org/html/2402.13604v3)

The comparison of ordinary and legal-text decoding on the same frozen checkpoint measures what can be gained by constraining generation alone. Comparing legal-text decoding with an equally weighted hierarchy model then measures the combined change in target representation and training objective. The direct test of the weighting hypothesis is the paired comparison of equal and early-weighted hierarchy models on the same validation records, with the training recipe and checkpoint-selection rule held fixed. Record where freely generated single-code predictions first diverge from the target. If errors diverge later but exact match stays constant, the model preserves more of the correct prefix on erroneous predictions. An improvement in full-code accuracy would require more records with the entire code set correct.
