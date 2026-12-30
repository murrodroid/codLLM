"""Versioned beam_set_v1 objective for single-GPU Frontier fine-tuning."""

from __future__ import annotations

from itertools import permutations
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint

from codllm.labels.hierarchy import LabelCodec
from codllm.trainer_logging import StageScopedSeq2SeqTrainer

Codes = tuple[str, ...]
BEAMS = 4
RANK_ROWS = 16
RANK_INTERVAL = 8
MARGIN = 1.0
RANK_WEIGHT = 0.1
CHUNK = 288


def legal_table(codec: LabelCodec) -> torch.Tensor:
    """Index legal siblings by target token, with the target itself in column zero.

    Full-depth Frontier leaves always have the same two successors. Every other
    token has a unique parent, including chapter tokens after a separator.
    """
    if codec.mode != "hierarchy" or codec.weights != (1.0,) * 4 or any(len(c) != 7 for c in codec.codes):
        raise ValueError("beam_set_v1 requires equal weights and four-level Frontier paths.")
    groups = {}
    for code in codec.codes:
        tokens = codec.encode_targets([code], 5)[0]
        for i, token in enumerate(tokens):
            if token not in groups:
                legal = codec.allowed(tokens[:i], 43 - i)
                for target in legal:
                    groups[target] = [target, *(v for v in legal if v != target)]
    groups[codec.pad_id] = [codec.pad_id]
    width = max(map(len, groups.values()))
    table = torch.full((max(groups) + 1, width), -1, dtype=torch.long)
    for token, options in groups.items():
        table[token, :len(options)] = torch.tensor(options)
    return table


def path_scores(logits: torch.Tensor, labels: torch.Tensor, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum conditional log probabilities and count branching decisions for each ordered path."""
    ids = table[labels]
    values = logits.gather(-1, ids.clamp_min(0)).float().masked_fill(ids < 0, -torch.inf)
    return values.log_softmax(-1)[..., 0].sum(-1), (ids[..., 1] >= 0).sum(-1)


def mine(model: Any, inputs: dict[str, torch.Tensor], gold: list[Codes], budget: int) -> dict[int, Codes]:
    """Take the highest-ranked distinct wrong set per sampled row without backpropagating through search."""
    count = min(len(gold), RANK_ROWS)
    previous = model.training
    codec = model.icd10h_codec
    try:
        model.eval()
        with torch.no_grad():
            beams = model.generate(
                input_ids=inputs["input_ids"][:count],
                attention_mask=inputs["attention_mask"][:count],
                num_beams=BEAMS,
                num_return_sequences=BEAMS,
                do_sample=False,
                length_penalty=0.0,
                early_stopping="never",
                max_new_tokens=budget,
            )
    finally:
        model.train(previous)
        torch.clear_autocast_cache()
    candidates = {}
    for index, sequence in enumerate(beams.tolist()):
        row = index // BEAMS
        if row in candidates:
            continue
        # HF can pad finished beams with additional EOS tokens when pad_id is zero.
        end = sequence.index(codec.eos_id)
        text = codec.decode_batch([sequence[:end + 1]])[0]
        codes = tuple(sorted(set(text.split(codec.separator))))
        if codes != gold[row] and len(codes) <= 5:
            candidates[row] = codes
    return candidates


def set_loss(
    model: Any,
    inputs: dict[str, torch.Tensor],
    table: torch.Tensor,
    budget: int,
    rank: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginalize all distinct orders for each gold and mined set using shared encoder states."""
    codec = model.icd10h_codec
    texts = codec.decode_batch(inputs["labels"].tolist())
    gold = [tuple(sorted(set(text.split(codec.separator)))) for text in texts]
    if any(not 1 <= len(group) <= 5 for group in gold):
        raise ValueError("Expected one to five distinct training codes.")
    negatives = mine(model, inputs, gold, budget) if rank else {}
    paths, owners, groups = [], [], []
    for row, codes in [*enumerate(gold), *negatives.items()]:
        start = len(paths)
        paths.extend(codec.separator.join(order) for order in permutations(codes))
        groups.append(list(range(start, len(paths))))
        owners.extend([row] * len(groups[-1]))
    targets = codec.encode_targets(paths, budget)
    mask = inputs["attention_mask"]
    hidden = model.get_encoder()(input_ids=inputs["input_ids"], attention_mask=mask).last_hidden_state

    def score(states: torch.Tensor, rows: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute large decoder chunks on backward to bound memory for five-code batches."""
        decoder = model.prepare_decoder_input_ids_from_labels(labels=labels)
        output = model(
            encoder_outputs=(states.index_select(0, rows),),
            attention_mask=mask.index_select(0, rows),
            decoder_input_ids=decoder,
            use_cache=False,
        )
        return path_scores(output.logits, labels, table)

    # Bound expanded cross-attention states even for batches with a 256-token description.
    chunk_size = min(CHUNK, max(1, 32768 // mask.shape[1]))
    chunks = []
    for start in range(0, len(paths), chunk_size):
        batch = targets[start:start + chunk_size]
        width = max(map(len, batch))
        labels = torch.tensor([t + [codec.pad_id] * (width - len(t)) for t in batch], device=hidden.device)
        rows = torch.tensor(owners[start:start + chunk_size], device=hidden.device)
        if len(paths) > chunk_size:
            chunks.append(checkpoint(score, hidden, rows, labels, use_reentrant=False))
        else:
            chunks.append(score(hidden, rows, labels))
    scores, counts = (torch.cat(parts) for parts in zip(*chunks, strict=True))
    width = max(map(len, groups))
    ids = torch.tensor([g + [-1] * (width - len(g)) for g in groups], device=hidden.device)
    totals = scores[ids].masked_fill(ids < 0, -torch.inf).logsumexp(-1)
    positive = totals[:len(gold)]
    # All permutations of a set have the same number of branching decisions.
    nll = -positive.sum() / counts[ids[:len(gold), 0]].sum()
    hinge = positive.new_zeros(())
    if negatives:
        matching = positive[torch.tensor(list(negatives), device=hidden.device)]
        hinge = (MARGIN + totals[len(gold):] - matching).relu().mean()
    return nll, hinge


class BeamSetTrainer(StageScopedSeq2SeqTrainer):
    """Keep normal greedy evaluation and resume the mining schedule from the optimizer step."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Build the training-only grammar table once per allocation."""
        super().__init__(*args, **kwargs)
        self.table = legal_table(self.model.icd10h_codec).to(self.args.device)
        self.budget = self.args.generation_max_length - 1
        if self.budget < 30:
            raise ValueError("Insufficient budget for unconstrained five-code stop decisions.")

    def compute_loss(
        self, model: Any, inputs: dict[str, torch.Tensor], return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> Any:
        """Optimize normalized set NLL plus a sampled complete-set margin loss."""
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        rank = self.state.global_step % RANK_INTERVAL == 0
        nll, hinge = set_loss(model, inputs, self.table, self.budget, rank)
        loss = nll + RANK_WEIGHT * hinge
        if return_outputs:
            return loss, {"loss": loss, "set_nll": nll, "beam_hinge": hinge}
        return loss
