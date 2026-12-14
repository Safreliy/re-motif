"""The entropy penalty depends on counts across a map, not single-choice confidence."""
from pathlib import Path
import sys
import unittest
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from rate_val import entropy,rate
from model import Mosaic


class RateTest(unittest.TestCase):
    def test_marginal(self):
        torch.set_num_threads(1)
        codes = torch.tensor([[0,0,0,0],[0,1,0,1]])
        x = torch.nn.functional.one_hot(codes,2).double().requires_grad_()
        v = entropy(x,.45)
        self.assertLess(v[0].item(),.5)
        self.assertEqual(v[1].item(),1.)
        self.assertTrue(torch.equal(v,entropy(7*x,.8)))
        a, = torch.autograd.grad(v.sum(),x)
        q = (x.detach().sum(1)+.5)/5
        d = -(q.log2()+1/torch.log(torch.tensor(2.,dtype=torch.double)))/5
        p = (x/.45).softmax(-1)
        expected = p*(d[:,None]-(p*d[:,None]).sum(-1,keepdim=True))/.45
        torch.testing.assert_close(a,expected)

    def test_streams(self):
        for h in (True,False):
            lib = Mosaic(hier=h,M=8).library()
            net = Mosaic(hier=h,route="learned",library=lib,M=8)
            cost = rate(net,1.)
            self.assertLessEqual(float(cost.detach()),5 if h else 18)
            grad = torch.autograd.grad(cost,(net.route_logits,net.addr_logits))
            self.assertTrue(all(v.norm()>0 for v in grad))


if __name__=="__main__":
    unittest.main()
