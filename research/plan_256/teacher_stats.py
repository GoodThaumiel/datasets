"""Compute exact teacher diagnostics on unpadded, full-vocabulary rows.
Use one chunk of positions at a time. Both teachers score the same OFF IDs.
Never pass top-k logprobs, a local TP shard or post-greedy one-hot values.
"""

import torch


def projector(width, dim=128, seed=20261231):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(2, (width, dim), generator=rng, device="cpu")
    return (signs.float() * 2 - 1) / dim**0.5


@torch.no_grad()
def score(logits, labels, vocab_size, proposal=None):
    """labels[i] is predicted by logits[i]. No shift performed here.
    proposal=-1 marks a slot without an observed proposal.
    """
    if (
        logits.ndim != 2
        or logits.shape[1] != vocab_size
        or vocab_size < 2
        or labels.shape != logits.shape[:1]
        or labels.dtype != torch.long
    ):
        raise ValueError("invalid full vocabulary or label shape/dtype")
    if not ((labels >= 0) & (labels < vocab_size)).all():
        raise ValueError("label outside vocabulary")
    z = logits.float()
    if not torch.isfinite(z).all():
        raise ValueError("expected finite unprocessed logits")
    y = z.gather(1, labels[:, None]).squeeze(1)
    top, best = z.max(dim=1)
    second = z.topk(2, dim=1).values[:, 1]
    nll = torch.logsumexp(z, dim=1) - y
    out = {
        "nll": nll,
        "p_y": (-nll).exp(),
        "argmax": best,
        "agrees": best.eq(labels),
        "top_gap": top - second,
        "regret": top - y,
    }
    if proposal is not None:
        if (
            proposal.shape != labels.shape
            or proposal.dtype != torch.long
            or not ((proposal >= -1) & (proposal < vocab_size)).all()
        ):
            raise ValueError("invalid proposal")
        q = z.gather(1, proposal.clamp_min(0)[:, None]).squeeze(1)
        out["label_minus_draft"] = (y - q).masked_fill(proposal < 0, float("nan"))
    return out


def first_failure(selected, target, valid):
    """Block-local diagnostic with a clean anchor excluded, shape [..., 7].
    The first hole closes the path. Pass only blocks beginning on a supervised
    answer slot. Do not treat simulated blocks as engine verification events.
    """
    if (
        selected.shape != target.shape
        or selected.shape != valid.shape
        or selected.shape[-1] != 7
    ):
        raise ValueError("expected aligned block8 prediction slots")
    valid = valid.bool()
    hit = selected.eq(target)
    chain = (valid & hit).long().cumprod(dim=-1).bool()
    previous = torch.cat((torch.ones_like(chain[..., :1]), chain[..., :-1]), -1)
    reached = previous & valid
    return reached, reached & ~hit
