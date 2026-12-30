"""Synthetic tensor example only. No model or external files are loaded."""

import torch

from align import align
from plan_loss import plan_loss
from teacher_stats import projector


def demo():
    torch.manual_seed(7)
    # Toy markers. OFF prefix length 3, ON prefix length 5. Answer includes EOS.
    off = torch.tensor([2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18])
    on = torch.cat([torch.tensor([2, 3, 5, 6, 4]), off[3:]])
    y = torch.zeros_like(off, dtype=torch.bool)
    y[3:] = True
    r = projector(32, 16)
    teachers = []
    for tokens, start in [(off, 3), (on, 5)]:
        h = torch.randn(len(tokens), 32)
        argmax = tokens.roll(-1)
        if start == 5:
            argmax[start + 2] = 1  # deliberately disagree on one label
        teachers.append(align(off, 3, tokens, start, h, argmax, y, r))
    # Anchor at OFF index 3. Only the next seven prediction slots are supervised.
    ix = torch.arange(4, 11).view(1, 1, 7)
    mask = torch.ones_like(ix)
    z = torch.randn(1, 1, 7, 24, requires_grad=True)
    gate = (teachers[0][2] & teachers[1][2])[None, :]
    losses = [plan_loss(z, ix, mask, f[None, :, :], gate) for f, _, _ in teachers]
    gradients = [torch.autograd.grad(loss, z)[0] for loss in losses]
    assert all(torch.isfinite(g).all() and g.norm() > 0 for g in gradients)
    assert all(g[0, 0, 2].abs().sum() == 0 for g in gradients)
    print("Synthetic tensor smoke test passed. No model results or updates.")


if __name__ == "__main__":
    demo()
