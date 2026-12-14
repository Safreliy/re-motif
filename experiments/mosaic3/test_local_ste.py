"""Directional gradient formula and zero/tie treatment."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import Mosaic
from local_ste import gradients,mixed_loss,diagnostics,take,inputs


class DerivativeTest(unittest.TestCase):
    def test_direction(self):
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(162)
        x = torch.randn(18,64,dtype=torch.double,generator=g)
        y = torch.randint(5,(18,),generator=g)
        for h in (False,True):
            net = Mosaic(hier=h,route="learned",seed=123).double()
            row = net.export()
            ce,d = gradients(row,x,y)
            exact = torch.nn.functional.cross_entropy(net.compile_hard()(x[None])[0],y)
            self.assertAlmostEqual(float(exact),ce,places=11)
            p = torch.nn.functional.one_hot(torch.tensor(row["routes"]),4).double()
            l,i,b = np.unravel_index(np.abs(d).argmax(),d.shape)
            e = torch.zeros_like(p)
            e[l,i,b] = 1
            e[l,i,row["routes"][l][i]] = -1
            step = 1e-5
            diff = (mixed_loss(row,x,y,p+step*e)-mixed_loss(row,x,y,p-step*e))/(2*step)
            self.assertAlmostEqual(float(diff),d[l,i,b],places=8)
            # Explicit softmax Jacobian times the output derivative equals autograd STE.
            tau = .71
            loss = torch.nn.functional.cross_entropy(net(x[None],tau)[0],y)
            grad, = torch.autograd.grad(loss,net.route_logits)
            q = (net.route_logits/tau).softmax(-1)
            delta = torch.from_numpy(d)
            expected = q*(delta-(q*delta).sum(-1,keepdim=True))/tau
            torch.testing.assert_close(grad,expected,rtol=1e-9,atol=1e-12)

    def test_ties_and_guard(self):
        a = np.array([[0,0,1],[0,-2,-1]],float)
        b = np.array([[1e-10,0,2],[3e-10,-2,1]])
        report = diagnostics(a,b)
        self.assertEqual(report["sign"]["both_zero"],.5)
        self.assertEqual(report["sign"]["agree"],2/3)
        self.assertEqual(report["best"],1.)
        self.assertEqual(take(a)[1].tolist(),[False,True])
        with self.assertRaises(ValueError):
            inputs("",16,True)


if __name__=="__main__":
    unittest.main()
