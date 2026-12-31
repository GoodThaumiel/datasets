"""Optional parity probe, run in the actual NeMo training environment, CPU only."""
import inspect

import torch
from torch.nn import functional as F

from demo import fake
from nemo_bridge import cache_rows, extend, selector_term
from selector import objective


def compare(selector_cls, loss_cls, trials=12):
    torch.set_num_threads(1)
    torch.manual_seed(72)
    d = loss_cls(loss_type="dpace", dpace_alpha=.5, normalize="mean")
    for i in range(trials):
        b, state = fake(i)
        old = selector_cls(vocab_size=31, hidden_size=12, rank=8, top_k=16)
        old.load_state_dict(state, strict=True)
        new = extend(old, "two")

        def shape(x):
            return x.unflatten(0, (2, 4))

        h, u, c, valid, nll = map(shape, (b.hidden, b.unary, b.ids, b.valid.float(), b.nll))
        y = shape(torch.cat((b.anchor[:, None], b.y), 1))
        z = old.pair_scores(h, u, c, y[..., :-1])
        z2 = new.pair_scores(h, u, c, y[..., :-1])
        torch.testing.assert_close(z, z2)
        match = y[..., 1:, None].eq(c)
        idx, inside = match.long().argmax(-1), match.any(-1)
        ce = F.cross_entropy(z.flatten(0, 2).float(), idx.flatten(), reduction="none").view_as(valid)
        previous, den = d.weighted_mean(ce, nll, valid, value_mask=valid*inside, total_blocks=512)
        actual, den2 = selector_term(d, z2, idx, inside, valid, nll, num_anchors=512)
        torch.testing.assert_close(den, den2)
        torch.testing.assert_close(previous, actual)
        previous.backward()
        actual.backward()
        for name, p in old.named_parameters():
            torch.testing.assert_close(p.grad, dict(new.named_parameters())[name].grad, atol=1e-7, rtol=1e-5)
        cached = cache_rows(h, u, c, y, valid, nll)
        for rho in (0, .5):
            offline, _ = objective(new, cached, denominator=1024, rho=rho)
            online, _ = selector_term(d, z2, idx, inside, valid, nll, num_anchors=512, rho=rho)
            torch.testing.assert_close(offline, online)
        logits = torch.randn(8, 7, 31)
        p, ids, _ = old.walk(b.hidden, logits, b.anchor, 0.)
        q, ids2, _ = new.walk(b.hidden, logits, b.anchor, 0.)
        if not torch.equal(ids, ids2) or not torch.equal(p, q):
            raise AssertionError("greedy mismatch")
    print(f"{trials} synthetic FP32 batches matched. No checkpoint loaded.")


if __name__ == "__main__":
    from nemo_automodel.components.loss.dllm_loss import DFlashDecayLoss
    from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import CandidateSelector

    for cls in (CandidateSelector, DFlashDecayLoss):
        print(cls.__name__, inspect.getfile(cls))
    compare(CandidateSelector, DFlashDecayLoss)
