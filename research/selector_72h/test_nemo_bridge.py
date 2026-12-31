import unittest
import torch

from demo import fake
from selector import dpace, objective
from nemo_bridge import GreedySelector, cache_rows, extend, resume_batches, selector_term


class MockLoss:
    loss_type = "dpace"

    def position_weights(self, nll, mask):
        return dpace(nll.flatten(0, 1), mask.bool().flatten(0, 1)).view_as(mask)

    def weighted_mean(self, ce, nll, mask, value_mask, total_blocks):
        denom = ce.new_tensor(len(ce)*total_blocks)
        return (ce*self.position_weights(nll, mask)*value_mask).sum()/denom, denom


class BridgeTests(unittest.TestCase):
    def test_native_shapes_weights_and_gradients(self):
        torch.set_num_threads(1)
        b, s0 = fake()
        orig = GreedySelector(31,12,8,16)
        orig.load_s0(s0)
        rng = torch.get_rng_state()
        m = extend(orig, "two")
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with torch.no_grad():
            m.older[0].weight.normal_()
        old = lambda t: t.unflatten(0,(2,4))
        target = old(torch.cat([b.anchor[:,None],b.y],1))
        h, u, c, mask, nll = map(old, (b.hidden,b.unary,b.ids,b.valid,b.nll))
        u = u.clone().requires_grad_()
        h = h.clone().requires_grad_()
        exported = cache_rows(h,u,c,target,mask.float(),nll)
        self.assertFalse(exported.hidden.requires_grad)
        scores = m.pair_scores(h,u,c,target[...,:-1])
        torch.testing.assert_close(scores.flatten(0,1), m(exported)[0])
        match = c == target[...,1:,None]
        for rho in (0,.5,1):
            result, denom = selector_term(MockLoss(), scores, match.long().argmax(-1), match.any(-1),
                                          mask.float(), nll, num_anchors=512, rho=rho)
            self.assertEqual(denom,1024)
            torch.testing.assert_close(result,objective(m,exported,denominator=1024,rho=rho)[0])
        result.backward()
        for x in [h, u, m.older[0].weight]:
            self.assertGreater(float(x.grad.norm()),0)

    def test_greedy_shape_and_lag(self):
        b, state = fake()
        m = GreedySelector(31,12,8,16,"three")
        m.load_s0(state)
        with torch.no_grad():
            m.older[1].weight.normal_()
        z = torch.randn(8,7,31)
        p,c,q = m.walk(b.hidden,z,b.anchor,0)
        self.assertIsNone(q)
        s = m.pair_scores(b.hidden,z.gather(-1,c),c,torch.cat([b.anchor[:,None],p[:,:-1]],1))
        self.assertTrue(torch.equal(c.gather(-1,s.argmax(-1,keepdim=True)).squeeze(-1),p))
        with self.assertRaises(ValueError):
            m.walk(b.hidden,z,b.anchor,1)

    def test_cursor_with_skipped_microbatches(self):
        plan = ["ok0","skip","ok2","ok3"]
        self.assertEqual(list(resume_batches(plan,epoch=1,next_batch=3,expected_next_key="ok3")),
                         [(1,3,"ok3")])
        self.assertFalse(list(resume_batches(plan,epoch=1,next_batch=4,expected_next_key=None)))
        with self.assertRaises(ValueError):
            list(resume_batches(plan,epoch=1,next_batch=2,expected_next_key="ok3"))


if __name__ == "__main__":
    unittest.main()
