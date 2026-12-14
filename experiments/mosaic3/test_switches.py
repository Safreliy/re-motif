import sys
from pathlib import Path
import unittest

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))


import numpy as np
import torch

from model import Mosaic
from switches import METHODS, Switches, reference


class SwitchTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.lib = Mosaic(hier=True, seed=717).library()
        self.seeds = [8,9]
        self.x = torch.randn(2,11,64,generator=torch.Generator().manual_seed(0))

    def test_static(self):
        base = Mosaic(hier=True,T=2,map_seed=self.seeds,library=self.lib)
        for method in METHODS:
            net = Switches(method,self.seeds,self.lib)
            self.assertTrue(torch.equal(base.addr_logits,net.addr_logits))
            self.assertTrue(torch.equal(base.head,net.head))
            hard = net.compile_hard()(self.x)
            self.assertTrue(torch.equal(hard,net(self.x)))
            self.assertTrue(torch.equal(hard,net(self.x,selection="hard")))
            if method=="fixed":
                self.assertTrue(torch.equal(hard,base(self.x)))
            for j in range(2):
                z,fanout,paths = reference(net.export(j),self.x[j].numpy())
                np.testing.assert_allclose(z,hard[j].numpy(),rtol=0,atol=5e-6)
                self.assertTrue(paths.all())
                self.assertEqual(fanout.sum(),512)
                if net.rule in ("fixed","permute"):
                    self.assertTrue((fanout==2).all())
                if net.rule=="duplicate":
                    self.assertEqual((fanout==3).sum(),128)
                self.assertEqual(net.cost()["map_bits"],11720+(
                    0 if method=="fixed" else 256 if net.rule=="independent" else 128))

    def test_pair_ties(self):
        net = Switches("duplicate_random",self.seeds,self.lib)
        net.route_logits.zero_()
        self.assertTrue((net.bits()[:,:,:32]==0).all())
        self.assertTrue((net.bits()[:,:,32:]==1).all())
        z,fanout,_ = reference(net.export(),self.x[0].numpy())
        self.assertTrue((fanout!=2).all())
        np.testing.assert_allclose(z,net.compile_hard()(self.x)[0].numpy(),rtol=0,atol=5e-6)

    def test_grad(self):
        for rule in ("permute","duplicate","independent"):
            net = Switches(rule+"_learned",self.seeds,self.lib).double()
            x = self.x.double()
            r = net.route_logits
            def score(mode):
                return net(x,.57,mode).square().sum()
            g, = torch.autograd.grad(score("soft"),r)
            idx = np.unravel_index(int(g.abs().argmax()),g.shape)
            self.assertGreater(g[idx].abs(),1e-8)
            with torch.no_grad():
                orig = r[idx].item()
                eps = 1e-5
                r[idx]=orig+eps
                a=score("soft")
                r[idx]=orig-eps
                b=score("soft")
                r[idx]=orig
            self.assertAlmostEqual(g[idx].item(),float((a-b)/(2*eps)),places=8)
            grad, = torch.autograd.grad(score("ste"),r)
            self.assertGreater(grad.norm().item(),1e-6)
            if rule=="independent":
                continue
            ref = Switches("independent_learned",self.seeds,self.lib).double()
            with torch.no_grad():
                ref.route_logits[:,:,:32].copy_(r)
                ref.route_logits[:,:,32:].copy_(r if rule=="permute" else r.flip(-1))
            g, = torch.autograd.grad(ref(x,.57).square().sum(),ref.route_logits)
            left,right = g.chunk(2,2)
            torch.testing.assert_close(grad,left + (right if rule=="permute" else right.flip(-1)))


if __name__ == "__main__":
    unittest.main()
