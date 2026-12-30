"""Run directly with Python, assertions enabled."""

import json
from pathlib import Path

import torch

from align import align
from paired import estimate
from plan_loss import plan_loss, plan_terms
from teacher_stats import first_failure, projector, score

if not __debug__:
    raise RuntimeError("tests require assertions")
torch.manual_seed(101)
s = torch.randn(2, 2, 7, 11, requires_grad=True)
t = torch.randn(2, 10, 5, requires_grad=True)
ids = torch.tensor([[[1, 2, 3, 4, 5, 6, 7], [7, 8, 9, 10, 11, 12, 13]]] * 2)
m = torch.ones_like(ids).float()
m[0, 0, 3:] = 0
m[1, 1, :] = 0
v = torch.ones(2, 10, dtype=torch.bool)
v[0, 8] = False
with torch.no_grad():
    t[0, 8] = float("nan")
a, n = plan_terms(s, ids, m, t, v)
assert n.item() == 3 + 1 + 21
(a / n).backward()
assert t.grad is None and torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
assert (
    s.grad[0, 0, 3:].abs().sum()
    == s.grad[1, 1].abs().sum()
    == s.grad[0, 1, 1].abs().sum()
    == 0
)
p = plan_loss(s, ids, m, t, v)
assert torch.allclose(p, plan_loss(s, ids, m, 3 * t.flip(-1), v))
z = plan_loss(s, ids, m, t, ~torch.ones_like(v))
assert z.item() == 0 and torch.autograd.grad(z, s)[0].abs().sum() == 0
r = torch.randn(2, 10, 11)
aligned = r[torch.arange(2)[:, None, None], ids.clamp(0, 9)]
assert plan_loss(aligned, ids, m, r, v).item() == 0
assert plan_loss(aligned, ids, m, r.roll(1, dims=1), v) > 0
print(
    "OK: 25 pairs, invalid slots, gradients, stop-grad, zero mask, invariance, alignment"
)
off = torch.tensor([1, 2, 7, 8, 9])
on = torch.tensor([1, 2, 4, 5, 7, 8, 9])
hidden = torch.arange(14).reshape(7, 2).float().requires_grad_()
argmax = torch.tensor([0, 0, 0, 7, 3, 9, 0])
args = [off, 2, on, 4, hidden, argmax, torch.ones_like(off), torch.eye(2)]
a, v, g = align(*args)
assert torch.equal(a[2:], hidden[3:6]) and not a.requires_grad
assert v.tolist() == [0, 0, 1, 1, 1] and g.tolist() == [0, 0, 1, 0, 1]
on[-1] = 0
try:
    align(*args)
except ValueError:
    pass
else:
    raise AssertionError("answer mismatch not detected")
print("OK: pre-token indexing, agreement gates, EOS, answer mismatch rejected")
cfg = json.loads(Path(__file__).with_name("pilot.json").read_text())
assert (
    len(cfg["sources"]) * len(cfg["languages"]) * sum(cfg["bin_quotas"])
    == cfg["max_calls"]
    == 256
)
assert torch.equal(projector(5), projector(5))
logits = torch.tensor([[1.0, 0.0, 1.0], [1.0, 3.0, 0.0]])
labels = torch.tensor([2, 1])
stats = score(logits, labels, 3, torch.tensor([1, -1]))
assert stats["agrees"].tolist() == [False, True] and stats["regret"].tolist() == [
    0.0,
    0.0,
]
assert torch.allclose(
    stats["nll"], torch.nn.functional.cross_entropy(logits, labels, reduction="none")
)
assert stats["label_minus_draft"][0] == 1 and torch.isnan(stats["label_minus_draft"][1])
try:
    score(logits, labels, 6)
except ValueError:
    pass
else:
    raise AssertionError("accepted local vocab shard")
y = torch.ones((3, 7), dtype=torch.long)
q = y.clone()
q[0, 2:] = 2
q[1, 0] = 0
q[2, 5] = 2
ok = y.bool()
ok[2, 3] = False
reach, fail = first_failure(q, y, ok)
assert reach.sum(1).tolist() == [3, 1, 3] and fail.sum(1).tolist() == [1, 1, 0]
print(
    "OK: config, full-vocab NLL, ties, missing proposal, first failure and mask holes"
)
rows = [
    {
        "lang": l,
        "source": d,
        "source_group": f"{l}_{d}_{i}",
        "off_nll": 1.0,
        "on_nll": 0.75,
    }
    for l in cfg["languages"]
    for d in cfg["sources"]
    for i in range(16)
]
assert estimate(rows, 40)["ci95"] == [0.25, 0.25]
assert (
    estimate(rows[1:], 40)["ci95"] is None and estimate(rows[16:], 40)["gain"] is None
)
try:
    estimate(rows + rows[:1], 40)
except ValueError:
    pass
else:
    raise AssertionError("duplicate group accepted")
print(
    "OK: equal-cell paired bootstrap, missing cells, insufficient coverage and duplicates"
)
