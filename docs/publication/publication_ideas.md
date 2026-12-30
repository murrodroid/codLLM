# Publication ideas

This working document tracks exploratory ideas for codLLM, their progress, and their observed results. When an idea succeeds in a matched evaluation, record the evidence and the decision about incorporating it into the [publication plan](publication_plan.md) or [results](publication_results.md).

## Which records should go to review?

**First round completed, 24 December 2026.** On the [full internal test](reference/results.md#frontier-review-experiments),
C1b used one ordinary checkpoint and caught 220 and 146 more errors than the B2 replay at 5% and
10%. C1d added the hierarchy and increased those gains to 397 and 289. At 20% C1d trailed by four.
C2 adaptive review improved median capture at larger budgets under simulated feedback. Its apparent
20% gain depends heavily on which tied example is inspected first. The C4 and C6 blends did not
beat C1d at 5% or 10%. The original proposal and archived B2 comparison below predate this replay
and expert corrections. No deployment threshold was selected.

### What changes the outcome?

Hold the 11,172 ordinary Frontier errors fixed across 76,929 internal test records. The strongest
earlier alternative varies with the budget. The last column changes the coder while keeping exactly
the same B2 review queue. It counts net errors prevented among records left to automation.

| Review share | B2 queue catches | Best earlier ranking at this share | Extra catches | Additional errors prevented by B2 coding |
|---|---:|---|---:|---:|
| 1% | 641 | Decoder only or combined, 603 | 38 | 288 |
| 5% | 3,032 | Decoder only, 2,518 | 514 | 105 |
| 10% | 4,101 | Decoder only, 3,349 | 752 | 26 |
| 20% | 4,604 | Boosted, 4,328 | 276 | 0 |
| 30% | 5,392 | Full-validation entropy, 5,528 | −136 | 0 |

These are descriptive comparisons with the [earlier rankings](reference/frontier_test.json), each
selected here for illustration at that budget. [B2](reference/frontier_b2_test.json) made 388 fewer
errors overall. At 10% review, 362 of those net gains were inside the queue. With ordinary codes fixed,
B2 flagged 256 of 323 single-code errors on wording occurring once, versus 128 for the older
decoder-plus-history queue. Equal net counts can conceal different errors and different review times.

### Proposed experiments in order

1. **Isolate the value of the hierarchy.** On development data, fit a direct predictor of ordinary
   exact-set error. Use the same gradient boosting settings, donor rows and linked folds in a two-by-two
   comparison. Vary row versus equal-description weighting, and ordinary decoder plus history features
   versus the same features with hierarchy likelihood, margin and agreement. Include unchanged B2,
   decoder-only and the [existing boosted detector](../../src/codllm/uncertainty/correctness.py).
   Preserve one ordinary emission per record across arms. Recompute missing private scores from the
   frozen checkpoints. Keep the simpler approach if the added ranking benefit is small or unstable
   relative to inference time. The [structured confidence literature](https://aclanthology.org/2020.acl-main.188/)
   motivates estimating correctness at the unit of interest, here a complete code set.
2. **Measure actual review value.** Compare row queues to a first pass over distinct wording followed
   by additional review within repeated groups. Count every manual inspection and never automatically
   propagate a correction. For B2's own predictions the interval from 15% to 25% added one catch in
   7,693 reviews. The [ten largest descriptions](reference/audits.md) cover 66.25% of test rows.
   Record distinct errors, corrected records per hour and reviewer disagreement. Test sensitivity to
   boundary ties and removing each large group, recomputing the queue at fixed coverage. Use paired
   resampling of linked description and source-record groups. Keep original results alongside reviewed
   references. The source-label disagreement CSV does not cover every disagreement between models.
   Blindly sample queue differences, accepted cases where codes differ and random controls.
3. **Test archive transfer.** Freeze features, comparison arms and budgets before evaluating either
   city. Fit each scorer on its own archive-excluded development data. Compare on identical ordinary
   codes, then measure B2 coding separately. Report wording seen in training, seen only in validation
   and unseen in both. Copenhagen has no multi-code rows. Amsterdam has 18.52%. The existing
   [history-only Copenhagen queue](reference/holdout_correctness.json) caught 2.04% of familiar-wording
   errors and 70.15% of unfamiliar-wording errors at 20% global review. This motivates an explicit
   [transfer check](https://aclanthology.org/2020.acl-main.503/). Exact B2 needs the
   [two excluded hierarchy fits](../../runs/publication/frontier_b2_holdouts.toml), submitted on
   24 December as array `31096192`. The [archive evaluation](reference/commands.md#archive-excluded-frontier-review)
   checks matching partitions and uses a separate validation fit for each city.
4. **Separate missing answers from wrong ordering.** Train one model to predict whether any candidate
   is correct and a second to rank candidates when the answer is present. Compare A3 and B3 pools,
   including a review option when all candidates look poor. B3 supplied 3,207 additional correct
   candidates on validation while B2 with B3 lost 35 net exact matches against B2. Compare the
   combined-loss checkpoint when ready, holding search and selection rules fixed.
5. **Limit further council work to one entropy comparison.** On the council's own test at 10% review,
   [pooled entropy](reference/frontier_entropy.json) caught 746 errors and the
   [single-model detector](reference/frontier_council.json) caught 867. Compare the entropy of the mean
   token distribution minus the mean of member entropies at the *same primary prefixes*. The saved
   self-entropies follow different prefixes and cannot produce this quantity. This
   [ensemble uncertainty measure](https://arxiv.org/abs/2002.07650) needs a new scoring pass, with
   fixed primary predictions and no voting. Defer expansion unless it improves on both controls
   across development groups and justifies two extra forward passes.

## Hierarchical ICD10h decoding

**Question.** Does predicting each level of an ICD10h code improve full-code set accuracy? Does weighting early decisions reduce broad-category errors while retaining fine-code accuracy?

**Progress, 13 December 2026.** Implemented legal-text decoding for existing checkpoints and a trainable four-level decoder with optional depth weighting. The implementation and experiment settings are in the [separate plan](../superpowers/plans/2026-12-13-icd10h-hierarchy-decoder.md).

**Engineering results.** Both codecs encoded and decoded all 14,088 distinct codes in the 2024 masterlist exactly, tested in 3,522 shuffled four-code targets. The hierarchy uses 26,710 node tokens and one separator. A CPU check with pretrained FLAN-T5-small, the full vocabulary, and a synthetic description produced finite weighted loss and gradients and generated a masterlist-valid prediction. Tiny random-model tests exercised training, checkpoint resume, and frozen validation. These checks measure implementation correctness.

**Study results, 23 December 2026.** Both hierarchy fits finished. On the
[matched validation rows](reference/results.md#frontier-decoder-trial), equal weighting increased full-code
exact match by 521 records (+0.69 percentage points) over ordinary Frontier. Giving each description equal
weight reversed the ordering (78.31% versus 78.59%). Early weighting matched 252 fewer records than ordinary
Frontier and scored below equal weighting at chapter, block and full-code levels. These comparisons use
selected checkpoints from one seed. The original legal-text control had a separator bug. The correction
passed a targeted replay, but the retained full validation export still matches the superseded run.

**Frozen hierarchy search, 23 December 2026.** [A1–A3](reference/results.md#frozen-hierarchy-search)
used the selected equal-weight checkpoint. Four-beam search gained 22 exact records over the same-run
greedy replay. Rescoring and summing both orders of each two-code set raised the net gain to 23.
Adding earlier stops and one-code extensions put the correct set in the candidate pool on 162 more rows
without changing any top-ranked prediction. No model weights changed.

**Frontier trial, 13 December 2026.** The ordinary-decoding baseline is the completed seed-777 COD-only Frontier model,
checkpoint 808832. Its grouped-COD validation exact match was 0.87574 and sample F1 was 0.88714. The trial uses
these saved scores for the baseline. LSF job `30760040` completed legal-text evaluation with the same weights on
the frozen validation rows. The two fresh hierarchy fits use level weights of `[1, 1, 1, 1]` and
`[1.5, 1.25, 1, 1]`, with the same 48-epoch masterlist pretraining, 120-epoch fine-tuning ceiling and patience 20.
The historical baseline reached patience 20 through a continuation from its patience-10 parent.
LSF accepted the equal-weight fit as `30760033[1]` and the early-weighted fit as `30760033[2]` at 18:20 Copenhagen time. Both were pending in `gpuh100` at submission.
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

### Combined beam ranking and set likelihood

The [new fit](../../runs/publication/frontier_beam_set.toml) repeats the equal hierarchy recipe from
FLAN-T5-base, seed 777. The original 48 epochs of masterlist pretraining use the ordinary path loss.
Historical fine-tuning changes the objective and retains the 120-epoch limit, patience 20 and greedy
validation macro-F1 selection. The intervention combines two changes, so this run cannot isolate their
individual effects.

For each historical or synthetic training example, the [trainer](../../src/codllm/training/beam_set.py)
sums the probabilities of every permutation of the distinct gold codes, including separator and EOS
probabilities. The batch loss divides the summed negative log set probabilities by the number of
branching decisions in one gold ordering per example.

At optimizer steps 0, 8, 16 and so on, four-beam search without dropout proposes alternatives for the
first 16 records of the shuffled batch. The first beam with a different set of at most five codes supplies
the negative. All orders of that set are rescored with gradients. For eligible rows, add 0.1 times the
mean positive part of `1 + log P(negative set) − log P(gold set)`. Search has zero length penalty.
The model never trains on validation candidates.

On 23 December, interactive H100 job `31074545` verified the original train, validation and test manifest
digests against the equal hierarchy. Ten optimizer steps on training data exercised both scheduled ranking
updates, evaluation and checkpoint selection. Separate backward tests included five-code examples and
256-token inputs. [Submission and comparison details](reference/commands.md#frontier-combined-training).

### Early-weighted checkpoint during masterlist pretraining, 13 December 2026

At epoch 4, checkpoint 4580 matched the complete target on 1 of 75,536 historical validation records. With the gold prefix supplied at each step, the checkpoint's generation constraint admitted every validation target through termination within the 43-token budget. In a separate seeded CPU replay on 128 multi-code validation records, the model recovered none of the 271 target code assignments. It predicted too few distinct codes on 78 records. At the chapter level it recovered 57 of 233 target chapter assignments. Each distinct chapter within a record counted once. These observations locate errors in the model's choices even when the target path is available. The checkpoint predates historical fine-tuning and cannot establish the effect of depth weighting.

### Fine-tuning at epoch 23, 14 December 2026

The early-weighted run and ordinary Frontier parent `29343382_2` reached step 209,024 on the same schedule.
Their validation manifests had identical SHA-256 checksums (75,536 rows). The values below come from the
epoch-23 validation histories. Checkpoint selection can yield different scores.

| Validation metric | Ordinary Frontier | Early-weighted hierarchy |
|---|---:|---:|
| Chapter exact match | 96.17% | 96.77% |
| Three-character block exact match | 91.59% | 91.68% |
| Full-code exact match | 87.68% | 86.43% |
| Single-code exact match | 88.19% | 86.97% |
| Multi-code exact match | 84.81% | 83.40% |
| Sample F1 | 89.04% | 87.91% |

The hierarchy matched 944 fewer complete sets despite higher chapter accuracy. Over epochs 19–23,
mean full-code exact match was 85.44% for the hierarchy and 87.55% for ordinary Frontier.
Attributing the chapter gain to weighting requires the equal-weight hierarchy comparison.

Council member 1 scored 94.69% at epoch 23 on a separate validation set. Multi-code records accounted for
2,070 of 31,032 council rows versus 11,447 of 75,536 Frontier rows. Applying Frontier's single/multi-code
proportions to the council's subgroup scores gives 93.75%. This adjustment accounts for 0.94 percentage
points of the observed difference. Other differences include the records within each subgroup and the
training pool (1,445,027 original council rows versus 1,372,247 Frontier rows).

One normalized description with a single consistent code accounted for 17,270 of 31,032 council validation
rows (55.65%). Excluding that group for diagnosis gives 2,070 multi-code rows out of 13,762 (15.04%),
close to Frontier's 15.15%. The four largest council descriptions covered 83.00% of rows. Each had
one consistent single-code target. Frontier's largest description covered 7.75%. Row-weighted exact
match therefore depends heavily on a few predictions in Council 1.

In 1,000 exploratory pairs of independent group permutations (NumPy seed 42), 9% produced an absolute
multi-code share gap at least as large as observed. The simulation used the 101,595 normalized description
groups from the original pool, each design's target fractions and the largest-remaining-row-deficit rule.
It measures variation in split composition. Estimating the effect on model accuracy would require predictions
on comparable records.

### Paired reporting decision, 14 December 2026

Report both measures for each selected checkpoint. On the verified validation export for ordinary Frontier
checkpoint 808832, exact match was **87.57% across 75,536 records** and **78.59% across 8,217 descriptions**.
The 8.98 percentage-point gap comes from weighting the same predictions differently. The second score
averages record-level correctness within each normalized description, then averages over descriptions.
This keeps conflicting reference labels visible and limits the influence of frequent descriptions.
The [council and decoder tables](reference/results.md#frontier-validation-results) report both measures.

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
