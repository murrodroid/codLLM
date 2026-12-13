# Optional ICD10h hierarchy decoder implementation plan

**Question.** Does predicting a cause-of-death code one hierarchy level at a time improve exact coding? Does giving broad decisions a larger training signal improve full-code accuracy or mainly reduce the severity of errors?

**Implemented interface.** Use `Config.icd10h_decoder_mode` and `CODLLM_ICD10H_DECODER_MODE`, with three values. Existing checkpoints default to legacy decoding. A checkpoint saved in hierarchy mode carries its own settings.

| Mode | Training | Generation |
|---|---|---|
| `legacy` (default when absent) | Current tokenizer, targets, model and loss | Current decoding |
| `legal_text` | Use a legacy checkpoint directly | Constrain the existing text tokens to complete masterlist codes and legal delimiters |
| `hierarchy` | Add one token per hierarchy node and train on paths with masked cross-entropy | Follow legal child nodes and emit complete codes |

### Enabling the experiment

Use a fresh output directory for each training condition. Add these entries to its experiment TOML under `[env]`:

```toml
CODLLM_ICD10H_DECODER_MODE = "hierarchy"
CODLLM_ICD10H_DEPTH_WEIGHTS = "[1.5, 1.25, 1, 1]"
CODLLM_UNCERTAINTY_EVAL = false
```

Omit the weights for equal weighting. Use `CODLLM_ICD10H_DECODER_MODE=legal_text` to score an existing ordinary checkpoint in inference or frozen evaluation. The evaluation control uses the configured harmonization masterlist and the original text vocabulary. The legal-text grammar compiles separate paths for a final code and a code followed by a separator, preserving FLAN tokens that span the final digit and comma. For a saved hierarchy model use codLLM's training, inference, or frozen-evaluation entry points to restore its codec. Generic Hugging Face generation alone does not install codLLM's decoding constraints. Calibrated uncertainty and correctness scoring currently require legacy decoding.

### Implementation sequence and acceptance checks

- [x] **1. Pin compatibility before changing model construction.** In `settings/schema.py` and `settings/env.py`, define and parse the mode and an optional `CODLLM_ICD10H_DEPTH_WEIGHTS` JSON array. Omitted weights mean one at every level. Require one positive finite weight per defined level for an explicit array in hierarchy mode. Reject incompatible explicit settings, including a hierarchy decoder on a classifier. In `evaluation/artifacts.py`, serialize new recipe fields only when they affect training. Treat legal-text decoding as evaluation provenance. With a saved legacy fixture, verify that an absent setting and explicit `legacy` yield identical recipe digests, split/cache keys, tokenizer IDs, model shapes, logits and generated IDs. Exercise an old checkpoint with no hierarchy metadata.

- [x] **2. Compile a versioned hierarchy from the reviewed masterlist.** Add `labels/hierarchy.py` and reuse the configured harmonization masterlist vocabulary in `data/handler.py`. Enumerate actual code forms before fixing the level rules. An illustrative path is `A → A00 → A00.0 → A00.000`. Distinguish structural prefixes from assignable endpoints, including endpoints with children. Require a unique reversible path for every assignable code and deterministic node IDs independent of masterlist row order. Test variable depths, shared prefixes and a gold label absent from the inventory. Surface incompatible labels with counts before training. Fit nothing to held-out text or label frequencies.

- [x] **3. Build the target codec and model vocabulary.** In `models/loaders.py` and `training/model_setup.py`, append namespaced tokens such as `<ICD:A00>` to the shared tokenizer for hierarchy runs. Preserve pretrained token IDs and weight rows, taking account of padded vocabulary capacity and the separate FLAN-T5 output projection. Initialize newly assigned node rows once, for example from their original text-piece rows. The encoder continues to receive ordinary historical text. In `data/preprocess.py` and `data/tokenization.py`, construct target IDs directly from the path, with a separator between codes and EOS at the end. Use the same codec during masterlist pretraining and fine-tuning. Check the actual target budget before encoding and reject truncation through a path. Test ordinary source text, both target-processing routes, multi-code round trips, and valid terminal prefixes.

- [x] **4. Train on legal choices with optional depth weighting.** Wire the objective through `training/trainer_factory.py` and the existing stage-scoped seq2seq trainer in `trainer_logging.py`, preserving continuation behavior. For each teacher-forced target action, mask logits to legal actions after the gold prefix and compute its negative log probability. Multiply by the weight for the target node's hierarchy level. Reset depth after a separator, give separator and EOS weight one, and ignore label padding. For the batch reduction, divide the summed weighted losses by the sum of weights over non-padding decisions with multiple legal actions. A forced transition contributes zero. Verify by hand on a tiny tree that weights of one give ordinary masked cross-entropy, illegal logits receive zero gradient, a larger root weight increases the root's gradient relative to the leaf's, and an all-forced batch yields a finite differentiable zero.

- [x] **5. Enforce the grammar through every generation path.** Implement shared constraints for trainer validation, `inference/generation.py`, and frozen evaluation in `evaluation/cli.py`. For hierarchy mode, derive each beam's legal moves from its own node-ID history. For the legal-text control, build a grammar over the existing tokenizer IDs and verify round trips at code/separator boundaries. Permit EOS or a separator only after an assignable code. Reserve enough remaining generation budget to finish a legal output. Convert hierarchy IDs back to the existing code-string format before metrics, parsing and export. Exercise greedy and beam generation, prefix-only nodes, assignable parents, and length limits. Route uncertainty scoring and calibration through the same codec and mask, or explicitly reject those optional combinations until supported. Bind fitted calibration artifacts to the checkpoint and decoding mode.

- [x] **6. Make hierarchy checkpoints self-contained.** Save the extended tokenizer, resized weights, ordered node-to-ID map, terminal flags, level rules, masterlist digest and resolved loss weights with each resumable and final hierarchy checkpoint. Mark the required codec version in model metadata. On reload, verify fingerprints and shapes before inference or resume. An absent mode setting should discover a hierarchy checkpoint's codec automatically. Missing or conflicting hierarchy assets must produce a specific error. Keep processed data and original split identities independent of target encoding. Fingerprint any cached tokenized targets with the codec identity. Verify save/load and interrupted resume on a tiny local random T5 model, including detection of a changed hierarchy. Run `uv run pytest tests/` on CPU.

### Matched evaluation

Use one frozen original partition, fresh output roots for new training, and the same backbone, data, multi-code order policy, training budget, selection metric and generation budget sufficient for complete outputs. Record generated lengths and decoding settings. Compare four conditions:

1. Score the same legacy checkpoint with ordinary and legal-text decoding to measure the effect of output validity alone.
2. Train a hierarchy model with all depth weights equal to one. Compare it with the legal-text result to estimate the combined effect of node tokens and hierarchy training.
3. Train the identical hierarchy model with a prespecified modest early-level weighting. For four verified levels, an illustrative vector is `[1.5, 1.25, 1, 1]`. Compare directly with the equal-weight run to isolate the weighting change.

Report full-code set exact match, sample F1, rare-code recall with support defined from training, and existing three-character metrics. On single-code rows, report the first divergent level during free generation. For multi-code rows, report set metrics and missing or surplus code counts. Use paired validation predictions and confirm a promising result across seeds before interpreting an accuracy gain. Keep private predictions on HPC and use archive holdouts only after validation choices are fixed.

### Follow-up from OccCANINE

OccCANINE scores target occupations against candidate code blocks regardless of block order, penalizes surplus blocks, and also trains a flat multi-label head. Its reported five-digit F1 was 0.963 for sequential decoding and 0.968 for flat decoding. This motivates an order-aware experimental control and a flat baseline. It supplies no estimate of the benefit of early-level weighting for ICD10h. [OccCANINE, Table 2 and Appendices L–M](https://arxiv.org/html/2402.13604v3)

Explore order-invariant training separately after the depth-weight comparison. For two distinct codes with equal-weight path likelihoods, score both complete orders under their own decoder histories and take the negative log of their summed probabilities, including EOS. Measure the distribution of codes per record before generalizing this to larger sets. Weighted path losses have a different probabilistic interpretation, so combining the objectives requires a separate design and comparison.
