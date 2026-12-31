"""DFlash2 fixed-anchor reference, not a production kernel. PyTorch 2.x.

Flatten the (microbatch, anchor) axes into N. Other axes are T=7, K=16, H.
Check input shards before use. Use identical dtype, top-k order and tie rules
on the production path. No future targets enter walk().
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Blocks:
    hidden: Tensor    # [N,T,H] draft output, AFTER the normalizer
    unary: Tensor     # [N,T,K] backbone logits, not probabilities
    ids: Tensor       # [N,T,K] aligned ordered candidates
    anchor: Tensor    # [N] actual visible input tokens
    y: Tensor         # [N,T] OFF reference tokens
    valid: Tensor     # [N,T] true through the last eligible token incl EOS
    nll: Tensor       # [N,T] full-vocab backbone NLL on y, even on misses

    def check(self, vocab: int, eos: int | None = None) -> None:
        n, t, k = self.ids.shape
        if min(n, t, k) < 1 or self.unary.shape != self.ids.shape:
            raise ValueError("candidate shape")
        if self.hidden.ndim != 3 or self.hidden.shape[:2] != (n, t):
            raise ValueError("hidden shape")
        if self.anchor.shape != (n,) or any(
            x.shape != (n, t) for x in (self.y, self.valid, self.nll)
        ):
            raise ValueError("label shape")
        if self.valid.dtype != torch.bool or (self.valid[:, 1:] & ~self.valid[:, :-1]).any():
            raise ValueError("mask must be a contiguous prefix")
        if eos is not None and (
            ((self.y[:, :-1] == eos) & self.valid[:, 1:]).any()
            or ((self.anchor == eos) & self.valid[:, 0]).any()
        ):
            raise ValueError("block continues after EOS")
        for x in (self.anchor, self.ids, self.y):
            if x.dtype != torch.long or (x < 0).any() or (x >= vocab).any():
                raise ValueError("all IDs including padding must be in vocab")
        for x in (self.unary, self.hidden, self.nll):
            if not x.is_floating_point() or not torch.isfinite(x).all():
                raise ValueError("non-finite or non-float cache; canonicalize padding")
        ordered = self.ids.sort(-1).values
        if ((ordered[..., 1:] == ordered[..., :-1]) & self.valid[..., None]).any():
            raise ValueError("duplicate candidate")
        if ((self.unary[..., 1:] > self.unary[..., :-1]) & self.valid[..., None]).any():
            raise ValueError("candidates out of order")
        if (self.nll[self.valid] < 0).any():
            raise ValueError("negative NLL")

    def cached(self) -> Blocks:
        return Blocks(*(getattr(self, f.name).detach().cpu().clone() for f in fields(self)))


def extract(hidden, logits, anchor, y, valid, k=16, chunk=32):
    """Tiny reference exporter. In the real hook reuse native topk and token_nll.
    For JOINT training preserve gradients of hidden and unary (no cached()).
    """
    unary, ids = logits.topk(k, dim=-1)
    with torch.no_grad():
        z = logits.detach().flatten(0, 1)
        labels = y.flatten()
        nll = torch.cat([
            F.cross_entropy(z[i:i+chunk].float(), labels[i:i+chunk], reduction="none")
            for i in range(0, len(labels), chunk)
        ]).reshape_as(y)
    return Blocks(hidden, unary, ids, anchor, y, valid, nll)


class PathSelector(nn.Module):
    """Load the three S0 tensors before training. Older offsets start at zero."""
    def __init__(self, vocab, width, rank, history="one"):
        super().__init__()
        if history not in ("one", "two", "three", "fixed", "gated"):
            raise ValueError(history)
        self.history = history
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab, rank))
        self.hidden_projection = nn.Linear(width, rank, bias=False)
        nn.init.normal_(self.predecessor_codebook, std=0.02)
        nn.init.zeros_(self.successor_codebook)
        count = {"one": 0, "three": 2}.get(history, 1)
        self.older = nn.ModuleList(nn.Linear(rank, rank, bias=False) for _ in range(count))
        for layer in self.older:
            nn.init.zeros_(layer.weight)
        if history == "gated":
            self.decay_logit = nn.Parameter(torch.zeros(rank))

    def load_s0(self, state):
        """Use an extracted selector-only state_dict with prefix stripped."""
        core = {"predecessor_codebook", "successor_codebook", "hidden_projection.weight"}
        if set(state) != core:
            raise ValueError("expected exactly three selector tensors")
        for key, param in self.named_parameters():
            if key in core:
                if param.shape != state[key].shape:
                    raise ValueError(key)
                with torch.no_grad():
                    param.copy_(state[key])
            elif torch.count_nonzero(param).item():
                raise ValueError("initialize extensions to zero before loading S0")

    def _step(self, prev, feature, unary, ids, past):
        # prev is the last token. past contains only earlier predecessor embeddings.
        last = F.embedding(prev, self.predecessor_codebook)
        state = last
        if past and self.history in ("fixed", "gated"):
            decay = 0.5 if self.history == "fixed" else self.decay_logit.sigmoid()
            memory = past[0]
            for old in past[1:]:
                memory = old + decay * memory
            state = state + self.older[0](memory)
        elif self.history in ("two", "three"):
            for layer, old in zip(self.older, reversed(past)):
                state = state + layer(old)
        gate = state * feature
        choices = F.embedding(ids, self.successor_codebook)
        scores = unary + torch.einsum("nr,nkr->nk", gate, choices)
        past.append(last)
        return scores, gate

    def _run(self, hidden, unary, ids, anchor, labels):
        h = self.hidden_projection(hidden)
        prev, past = anchor, []
        scores, gates, picks = [], [], []
        for j in range(ids.shape[1]):
            z, g = self._step(prev, h[:, j], unary[:, j], ids[:, j], past)
            p = ids[:, j].gather(-1, z.argmax(-1, keepdim=True)).squeeze(-1)
            scores.append(z)
            gates.append(g)
            picks.append(p)
            prev = p if labels is None else labels[:, j]
        return torch.stack(scores, 1), torch.stack(picks, 1), torch.stack(gates, 1)

    def forward(self, b: Blocks):
        """Teacher-force previous labels. Only the reached prefix is factual."""
        return self._run(b.hidden, b.unary, b.ids, b.anchor, b.y)

    @torch.no_grad()
    def walk(self, hidden, unary, ids, anchor):
        """Greedy, no access to labels. Ignore any padding at the caller."""
        return self._run(hidden, unary, ids, anchor, None)


@torch.no_grad()
def outcome(picks, y, valid):
    survived = ((picks == y) & valid).long().cumprod(1).bool()
    reached = torch.cat([torch.ones_like(valid[:, :1]), survived[:, :-1]], 1) & valid
    first = reached & ~survived
    return reached, first, survived


@torch.no_grad()
def dpace(nll, valid, alpha=0.5):
    """Use the full valid mask, before any candidate-membership filter."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha")
    confidence = alpha + (1 - alpha) * (-nll.float()).exp()
    product = confidence.masked_fill(~valid, 1).cumprod(1)
    return (product * valid).flip(1).cumsum(1).flip(1) * valid


@torch.no_grad()
def weights(base, eligible, first, rho=0.0, gamma=7.0):
    """Match total selector weight per block, including all-miss/short blocks."""
    if not (0 <= rho <= 1 and math.isfinite(gamma) and gamma > 0):
        raise ValueError("rho/gamma")
    w = base.float() * eligible
    if rho == 0:
        return w
    t = w.shape[1]
    pos = torch.arange(t, device=w.device)[None, :]
    fail = torch.where(first, pos, t).amin(dim=1, keepdim=True)
    shape = (-(pos - fail).clamp_min(0).float() / gamma).exp() * eligible
    total = shape.sum(1, keepdim=True)
    scale = w.sum(1, keepdim=True) / torch.where(total > 0, total, 1)
    return (1 - rho) * w + rho * shape * scale


def objective(model, b, *, denominator, rho=0.0, gamma=7.0, alpha=0.5,
              base_weights=None, head=None, beta=0.0):
    """Selector term only. In joint mode add unchanged native backbone loss.
    denominator = microbatch_size * configured_anchor_count, before accumulation.
    """
    if not math.isfinite(denominator) or denominator < len(b.anchor):
        raise ValueError("denominator must count all configured blocks")
    if not (math.isfinite(beta) and beta >= 0) or (beta and head is None):
        raise ValueError("verification head")
    scores, picked, gates = model(b)
    reached, first, survived = outcome(picked, b.y, b.valid)
    match = b.ids.eq(b.y[..., None])
    eligible = match.any(-1) & b.valid
    target = match.long().argmax(-1)
    ce = F.cross_entropy(scores.float().flatten(0, 1), target.flatten(),
                         reduction="none").reshape_as(target)
    base = dpace(b.nll, b.valid, alpha) if base_weights is None else base_weights.detach()
    if base.shape != b.valid.shape:
        raise ValueError("base weight shape")
    w = weights(base, eligible, first, rho, gamma)
    loss = (ce * w).sum() / denominator
    if beta:
        # Optional conditional head: only reached gates have the actual prefix.
        logits = head(gates).squeeze(-1).float()
        aux = F.binary_cross_entropy_with_logits(logits, survived.float(), reduction="none")
        loss = loss + beta * (aux * reached).sum() / reached.sum().clamp_min(1)
    return loss, dict(picked=picked, reached=reached, first=first, survived=survived,
                      eligible=eligible, weight=w, ce=ce.detach())
