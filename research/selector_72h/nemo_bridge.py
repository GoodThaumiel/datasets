"""Reference for a NeMo AutoModel DFlash2 overlay, without importing NeMo.

Use in an isolated recipe clone. Bind the native selector after loading S0 and
before wrapping/compiling/building an optimizer. Restore full extended weights
only after reconstructing a matching architecture. Greedy validation only.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from selector import Blocks, PathSelector, outcome, weights


class GreedySelector(PathSelector):
    def __init__(self, vocab_size, hidden_size, rank, top_k, history="one"):
        super().__init__(vocab_size, hidden_size, rank, history)
        self.top_k = top_k
        self.rank = rank

    def pair_scores(self, hidden, unary, candidate_ids, predecessor_ids):
        """NeMo passes [anchor, y1, ..., y6] in the last argument. No extra shift."""
        t, k = candidate_ids.shape[-2:]
        if k != self.top_k or predecessor_ids.shape != candidate_ids.shape[:-1]:
            raise ValueError("unexpected predecessor layout")
        pre = predecessor_ids.reshape(-1, t)
        h = self.hidden_projection(hidden).reshape(-1, t, self.rank)
        u = unary.reshape(-1, t, k)
        c = candidate_ids.reshape(-1, t, k)
        past, result = [], []
        for j in range(t):
            score, _ = self._step(pre[:, j], h[:, j], u[:, j], c[:, j], past)
            result.append(score)
        return torch.stack(result, 1).reshape_as(unary)

    def walk(self, hidden, logits, anchor_ids, temperature):
        if temperature != 0:
            raise ValueError("only greedy supported")
        u, ids = logits.topk(self.top_k, dim=-1)
        _, picks, _ = super().walk(hidden, u, ids, anchor_ids)
        return picks, ids, None


def extend(native, history):
    """Single-device materialized parameters, not meta/sharded/quantized tensors."""
    prev = native.predecessor_codebook
    if prev.is_meta:
        raise ValueError("materialize S0 before extending")
    vocab, rank = prev.shape
    width = native.hidden_projection.in_features
    # Construct on CPU without changing sampling RNG in the host recipe.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        result = GreedySelector(vocab, width, rank, native.top_k, history)
    result.to(device=prev.device, dtype=prev.dtype)
    result.load_s0(native.state_dict())
    result.train(native.training)
    return result


def cache_rows(pred_hidden, unary, candidate_ids, target_ids, pred_mask, base_token_nll):
    """At _selector_scores, retain the actual native topk, not a second sort.

    For export only. Use the input-stream override already applied to target_ids
    at slot zero. Preserve call/anchor keys and padding metadata separately.
    """
    if target_ids.shape[:-1] != pred_mask.shape[:-1] or target_ids.size(-1) != pred_mask.size(-1)+1:
        raise ValueError("include exactly one anchor")
    if not ((pred_mask == 0) | (pred_mask == 1)).all():
        raise ValueError("nonbinary mask")
    flat = lambda x: x.flatten(0, 1)
    return Blocks(flat(pred_hidden), flat(unary), flat(candidate_ids).long(),
                  flat(target_ids[..., 0]).long(), flat(target_ids[..., 1:]).long(),
                  flat(pred_mask).bool(), flat(base_token_nll)).cached()


def selector_term(loss_fn, scores, target_index, has_target, pred_mask, base_token_nll,
                  *, num_anchors, rho=0.0, gamma=7.0):
    """Replaces only weighted_mean for the selector. Shape [B,M,T,K].

    The greedy hit is determined by the winner *and* membership. An absent target
    often uses the placeholder index zero. Never let that count as a hit.
    """
    batch, m, t, k = scores.shape
    if not 0 < m <= num_anchors or getattr(loss_fn, "loss_type", None) != "dpace":
        raise ValueError("expected standard D-PACE with configured anchor budget")
    if any(x.shape != (batch, m, t) for x in (pred_mask, base_token_nll, has_target, target_index)):
        raise ValueError("expected unflattened DFlash2 inputs")
    mask = pred_mask * has_target.to(pred_mask.dtype)
    ce = F.cross_entropy(scores.flatten(0, 2).float(), target_index.flatten(),
                         reduction="none").reshape_as(pred_mask)
    if rho == 0:
        return loss_fn.weighted_mean(ce, base_token_nll, pred_mask,
                                     value_mask=mask, total_blocks=num_anchors)
    with torch.no_grad():
        valid = pred_mask.bool().reshape(-1, t)
        hit = (has_target.bool() & scores.argmax(-1).eq(target_index)).reshape(-1, t)
        _, first, _ = outcome(hit, torch.ones_like(hit), valid)
        base = loss_fn.position_weights(base_token_nll, pred_mask).reshape(-1, t)
        w = weights(base, mask.bool().reshape(-1, t), first, rho, gamma)
        denom = torch.tensor(batch * num_anchors, device=scores.device, dtype=torch.float32)
    return (ce * w.view_as(ce)).sum() / denom, denom


def resume_batches(plan, *, epoch, next_batch, expected_next_key):
    """Resume from a frozen rank-local batch plan before materializing examples.

    Keep original (epoch, batch_idx) for accumulation, RNG and final-batch tests.
    Supply the complete sequence of stable batch keys for THIS epoch and rank.
    """
    if type(epoch) is not int or epoch < 0 or type(next_batch) is not int or not 0 <= next_batch <= len(plan):
        raise ValueError("invalid cursor")
    key = plan[next_batch] if next_batch < len(plan) else None
    if key != expected_next_key:
        raise ValueError("batch plan or cursor drift")
    for index in range(next_batch, len(plan)):
        yield epoch, index, plan[index]
