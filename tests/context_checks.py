import unittest

import numpy as np
import torch

from experiments.stage33 import ContextRanker, ndcg, objective


class Stage33Tests(unittest.TestCase):
    def test_denominator_includes_missing_targets(self):
        data = {"total":np.array([2,1]),"y":np.array([[1,0,-1],[0,0,-1]])}
        got = ndcg(np.array([[2.,1.,8.],[2.,1.,7.]]),data)
        np.testing.assert_allclose(got,[1/(1+1/np.log2(3)),0])

    def test_padding_and_empty_history(self):
        x = torch.randn(2,5,3)
        hist = torch.zeros(2,4,7)
        hist[0,0,0] = 1.
        sim = torch.zeros(2,5,4,dtype=torch.int8)
        valid = torch.tensor([[True, True, True, False, False]]*2)
        seen = torch.zeros_like(valid)
        seen[0,0] = True
        for mode in ("list","cross","joint","experts"):
            net = ContextRanker(mode,np.array([[0.]*3,[1.]*3],dtype="float32")).eval()
            with torch.no_grad():
                s = net(x,hist,sim,valid,seen)
                t = net(x.masked_fill(~valid[:,:,None],500.),hist,sim,valid,seen)
            self.assertTrue(s.isfinite().all())
            torch.testing.assert_close(s[valid],t[valid])
            with torch.autocast("cpu",dtype=torch.bfloat16):
                value = net.train()(x,hist,sim,valid,seen)
            value[valid].mean().backward()
            self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))

    def test_losses_prefer_positive_and_ignore_padding(self):
        y = torch.tensor([[0,1,-1]])
        for loss in ("listmle","softmax","lambda"):
            s = torch.tensor([[2.,-1.,10.]],requires_grad=True)
            objective(s,y,torch.tensor([2]),loss).sum().backward()
            self.assertLess(float(s.grad[0,1]),0)
            self.assertGreater(float(s.grad[0,0]),0)
            self.assertEqual(float(s.grad[0,2]),0)


class Stage34Tests(unittest.TestCase):
    def test_new_models_and_zero_initial_correction(self):
        from experiments.stage34 import network
        norm = np.array([[0.] * 3, [1.] * 3], dtype="float32")
        x = torch.randn(2, 5, 3)
        hist = torch.zeros(2, 4, 7)
        sim = torch.zeros(2, 5, 4, dtype=torch.int8)
        valid = torch.ones(2, 5, dtype=torch.bool)
        for name in ("dcn", "residual", "small_list", "small_joint"):
            net = network(name, norm)
            scores = net(x, hist, sim, valid, valid)
            self.assertEqual(scores.shape, valid.shape)
            self.assertTrue(scores.isfinite().all())
            if name == "residual":
                torch.testing.assert_close(scores, torch.zeros_like(scores))
            scores.mean().backward()
