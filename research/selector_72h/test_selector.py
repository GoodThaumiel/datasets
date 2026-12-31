from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from demo import fake, update
from selector import PathSelector, dpace, extract, objective, outcome, weights


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(72)
        self.b, self.state = fake()

    def model(self, hist="one"):
        m = PathSelector(31, 12, 8, hist)
        m.load_s0(self.state)
        return m

    def test_original_formula_and_zero_extensions(self):
        b = self.b
        prev = torch.cat([b.anchor[:, None], b.y[:, :-1]], dim=1)
        gate = self.state["predecessor_codebook"][prev] * F.linear(
            b.hidden, self.state["hidden_projection.weight"])
        ref = b.unary + (gate.unsqueeze(-2) * self.state["successor_codebook"][b.ids]).sum(-1)
        orig = self.model()
        torch.testing.assert_close(orig(b)[0], ref)
        _, p, _ = orig.walk(b.hidden, b.unary, b.ids, b.anchor)
        for variant in ("two", "three", "fixed", "gated"):
            m = self.model(variant)
            self.assertTrue(torch.equal(m(b)[0], orig(b)[0]))
            self.assertTrue(torch.equal(m.walk(b.hidden, b.unary, b.ids, b.anchor)[1], p))

    def test_older_uses_anchor_only_from_slot_two_and_resets(self):
        b = self.b
        m = self.model("two")
        with torch.no_grad():
            m.older[0].weight.copy_(torch.eye(8))
        z, _, g = m(b)
        z0, _, g0 = self.model()(b)
        self.assertTrue(torch.equal(z[:, 0], z0[:, 0]))
        torch.testing.assert_close(g[:, 1] - g0[:, 1],
                                   m.predecessor_codebook[b.anchor] * m.hidden_projection(b.hidden)[:, 1])
        b2 = replace(b, y=(b.y + 2) % 31)
        self.assertTrue(torch.equal(m(b2)[0][:, 0], z[:, 0]))
        # A different previous row must not change any current-row feature.
        b3 = replace(b, y=b.y.clone())
        b3.y[0] = b2.y[0]
        self.assertTrue(torch.equal(m(b3)[0][1:], z[1:]))
        for j in range(7):
            changed = b.y.clone()
            changed[:, j:] = b2.y[:, j:]
            self.assertTrue(torch.equal(m(replace(b, y=changed))[0][:, :j+1], z[:, :j+1]))

    def test_teacher_and_walk_agree_until_first_rejection(self):
        b = self.b
        for hist in ("one", "two", "three", "fixed", "gated"):
            m = self.model(hist)
            with torch.no_grad():
                for layer in m.older:
                    layer.weight.normal_()
            z, p, _ = m.walk(b.hidden, b.unary, b.ids, b.anchor)
            labels = p.clone()
            for i in range(7):
                labels[i, i] = (labels[i, i]+1) % 31
            tf, q, _ = m(replace(b, y=labels))
            r, f, s = outcome(p, labels, b.valid)
            self.assertTrue(torch.equal(z[r], tf[r]))
            self.assertTrue(torch.equal(r, outcome(q, labels, b.valid)[0]))
            self.assertTrue(torch.equal(r.long(), f.long() + s.long()))
            self.assertTrue(torch.equal(r[:, 1:], s[:, :-1] & b.valid[:, 1:]))

    def test_distinct_first_failure_and_short_horizon(self):
        y = torch.zeros(3, 4, dtype=torch.long)
        v = torch.tensor([[1,1,1,1], [1,1,0,0], [1,1,1,1]], dtype=torch.bool)
        p = torch.tensor([[1,0,0,0], [0,0,1,1], [0,0,1,0]])
        r, f, s = outcome(p, y, v)
        self.assertEqual(r.sum(1).tolist(), [1,2,3])
        self.assertEqual(f.sum(1).tolist(), [1,0,1])
        self.assertEqual(s.sum(1).tolist(), [0,2,2])

    def test_dpace_full_mask_and_full_vocab_nll(self):
        b = self.b
        w = dpace(b.nll, b.valid)
        ref = torch.zeros_like(w)
        for i in range(len(w)):
            prod = 1.0
            for j in range(int(b.valid[i].sum())):
                prod *= .5 + .5 * torch.exp(-b.nll[i,j])
                ref[i, :j+1] += prod
        torch.testing.assert_close(ref, w)
        z = torch.randn(8, 7, 31)
        y = z.argmin(-1)
        c = extract(b.hidden, z, b.anchor, y, b.valid)
        self.assertFalse((c.ids == y[..., None]).any())
        torch.testing.assert_close(c.nll, -z.log_softmax(-1).gather(-1, y[...,None]).squeeze(-1))
        loss, m = objective(self.model(), c, denominator=8, rho=.5)
        self.assertEqual(float(loss), 0)
        self.assertEqual(int(m["first"].sum()), 7)

    def test_miss_starts_decay_even_when_it_has_no_selector_signal(self):
        w = torch.tensor([[7., 5., 4., 2.], [3., 2., 1., 0.]])
        mask = torch.tensor([[1,0,1,1], [1,1,1,0]], dtype=torch.bool)
        first = torch.tensor([[0,1,0,0], [0,0,0,0]], dtype=torch.bool)
        out = weights(w, mask, first, 1, 1)
        torch.testing.assert_close(out.sum(1), (w*mask).sum(1))
        self.assertEqual(float(out[0,1]), 0)
        torch.testing.assert_close(out[0,2]/out[0,0], torch.exp(torch.tensor(-1.)))
        torch.testing.assert_close(out[1], torch.tensor([2.,2.,2.,0.]))
        self.assertTrue(torch.equal(weights(w, mask, first, 0), w*mask))

    def test_loss_normalization_padding_and_gradients(self):
        b = self.b
        m = self.model("two")
        a, flags = objective(m, b, denominator=512)
        ref = (flags["ce"] * dpace(b.nll, b.valid) * flags["eligible"]).sum() / 512
        torch.testing.assert_close(a, ref)
        a.backward()
        self.assertGreater(float(m.older[0].weight.grad.norm()), 0)
        padded = replace(b, hidden=b.hidden.masked_fill(~b.valid[...,None], 3.),
                         nll=b.nll.masked_fill(~b.valid, 9.), y=b.y.masked_fill(~b.valid, 5))
        b_loss, _ = objective(m, padded, denominator=256)
        torch.testing.assert_close(2*a, b_loss)
        self.assertFalse(flags["weight"].requires_grad)

    def test_joint_gradients_and_freeze(self):
        b = self.b
        z = torch.randn(8, 7, 31, requires_grad=True)
        h = b.hidden.clone().requires_grad_()
        c = extract(h, z, b.anchor, b.y, b.valid)
        m = self.model()
        loss, _ = objective(m, c, denominator=8)
        loss.backward()
        for x in (h, z):
            self.assertGreater(float(x.grad.norm()), 0)
            x.grad = None
        opt = torch.optim.AdamW(m.parameters())
        update(m, opt, [(c.cached(), 8)])
        self.assertTrue(h.grad is None and z.grad is None)

    def test_head_gradients_enter_selector(self):
        b = self.b
        m, head = self.model(), torch.nn.Linear(8,1)
        l0, _ = objective(m, b, denominator=8)
        l1, _ = objective(m, b, denominator=8, head=head, beta=.1)
        (l1-l0).backward()
        self.assertGreater(float(m.hidden_projection.weight.grad.norm()), 0)
        self.assertGreater(float(head.weight.grad.norm()), 0)

    def test_cache_rejects_holes_nan_duplicates_out_of_range_and_eos(self):
        b = self.b
        hole = b.valid.clone()
        hole[0,2] = False
        for bad in [replace(b, valid=hole), replace(b, hidden=b.hidden * float("nan")),
                    replace(b, ids=b.ids * 0), replace(b, y=b.y-100)]:
            with self.assertRaises(ValueError):
                bad.check(31)
        with self.assertRaises(ValueError):
            b.check(31, eos=int(b.y[0,0]))


if __name__ == "__main__":
    unittest.main()
