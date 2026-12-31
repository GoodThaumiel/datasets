"""CPU smoke test on made-up tensors. No downloads, files, private data or server."""
from __future__ import annotations

import json

import torch

from selector import Blocks, PathSelector, extract, objective, outcome


def fake(seed=72):
    gen = torch.Generator().manual_seed(seed)
    n, t, h, v, r = 8, 7, 12, 31, 8
    b = extract(
        torch.randn(n, t, h, generator=gen),
        torch.randn(n, t, v, generator=gen),
        torch.randint(v, (n,), generator=gen),
        torch.randint(v, (n, t), generator=gen),
        torch.arange(t)[None, :] < torch.tensor([7, 7, 7, 5, 4, 2, 1, 0])[:, None],
    )
    # Give the smoke fixture a variety of accepted lengths.
    z = torch.randn(n, t, v, generator=gen)
    for i in range(n):
        z[i, :i, 1] += 10.0
    y = b.y.clone()
    for i in range(n):
        y[i, :i] = 1
    b = extract(b.hidden, z, b.anchor, y, b.valid)
    b.check(v)
    state = dict(predecessor_codebook=torch.randn(v, r, generator=gen) * 0.4,
                 successor_codebook=torch.randn(v, r, generator=gen) * 0.4,
                 **{"hidden_projection.weight": torch.randn(r, h, generator=gen) * 0.3})
    return b.cached(), state


def update(model, optimizer, micros, *, head=None, clip=1.0, **kw):
    """Single-rank fp32 reference. Each micro is (Blocks, configured denominator).
    Mirrors equal-microbatch accumulation, with actual count on the last update.
    """
    if not micros:
        raise ValueError("empty accumulation")
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    active = False
    for b, denominator in micros:
        loss, m = objective(model, b, denominator=denominator, head=head, **kw)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        active |= bool(m["eligible"].any() or (kw.get("beta", 0) and m["reached"].any()))
        partial = loss / len(micros)
        partial.backward()
        total += float(partial.detach())
    if not active:
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("no supervised positions; do not increment step")
    params = [p for g in optimizer.param_groups for p in g["params"]]
    norm = torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=total, grad_norm=float(norm))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(72)
    b, state = fake()
    runs = {}
    for name, history, rho in [("S0", "one", 0), ("S1", "one", 0),
                               ("S2", "one", 0.5), ("S3", "two", 0), ("S4", "two", 0.5)]:
        model = PathSelector(31, 12, 8, history)
        model.load_s0(state)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
        stats = None
        for _ in range(0 if name == "S0" else 3):
            stats = update(model, opt, [(b, 8)], rho=rho)
        _, p, _ = model.walk(b.hidden, b.unary, b.ids, b.anchor)
        reached, first, survived = outcome(p, b.y, b.valid)
        runs[name] = dict(last_update=stats, reached=int(reached.sum()),
                          first=int(first.sum()), accepted=int(survived.sum()))
    print(json.dumps(dict(synthetic_smoke_only=True, results=runs), indent=2))


if __name__ == "__main__":
    main()
