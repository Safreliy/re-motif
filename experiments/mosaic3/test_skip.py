"""Compare delayed-state compilation against direct port evaluation."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from skip import Delay
from skip_summary import paths
from model import Mosaic


def explicit(net,x,tau,mode):
    def choose(a):
        p = (a/tau).softmax(-1)
        if mode=="soft":
            return p
        winner = torch.nn.functional.one_hot(a.argmax(-1),a.size(-1)).to(p.dtype)
        return winner+(p-p.detach())

    history = [x]
    routes = choose(net.route_logits)
    idx = choose(net.addr_logits)
    blocks = (idx@net.bank[net.defs].flatten(1)).reshape(net.T,net.L,net.W,2,2,2)
    for l in range(net.L):
        d = 2**(l%4)
        options = (x.roll(-d,-1),x.roll(-2 if d==1 else -1,-1),
            history[max(l-1,0)].roll(-17,-1),history[max(l-2,0)].roll(-33,-1))
        second = sum(z*routes[:,l,:,j][:,None] for j,z in enumerate(options))
        h = torch.stack((x,second),-1)
        for i in range(2):
            h = torch.einsum("tnwi,twoi->tnwo",h,blocks[:,l,:,i])
            if i==0:
                h = h.tanh()
        x = ((h[...,0]+h[...,1].roll(d,-1))/2**.5).tanh()
        history.append(x)
    return x.bmm(net.head)+net.bias[:,None]


class DelayedTests(unittest.TestCase):
    def test_lengths(self):
        table = np.ones((1,2,2,2))
        row = dict(indices=np.zeros((4,64),int),routes=np.full((4,64),3,int),head=np.ones((64,5)))
        normal = paths(row,table,False)
        self.assertEqual(normal["counts"],[0,0,0,0,320*8**4])
        skipped = paths(row,table,True)
        # P[l+1]=4*z*(P[l]+P[max(l-2,0)]) counts paths per output by number of blocks.
        self.assertEqual(skipped["counts"],[0,0,320*48,320*64,320*512])
        self.assertEqual(skipped["delays"],[64,64,128])

    def test_delay(self):
        torch.set_num_threads(1)
        lib = Mosaic(hier=True,seed=645).library()
        g = torch.Generator().manual_seed(132)
        x = torch.randn(2,8,64,dtype=torch.double,generator=g)
        net = Delay(True,T=2,hier=True,library=lib,route="learned",map_seed=[99,100]).double()
        self.assertTrue(torch.equal(net.delayed[0],net.sources[0]))
        self.assertTrue(torch.equal(net.delayed[1,:,3:],net.sources[1,:,3:]+64))
        self.assertTrue(torch.equal(net.delayed[2,:,4],net.sources[2,:,4]+128))
        for mode in ("soft","ste"):
            y = net(x,tau=.63,selection=mode)
            z = explicit(net,x,.63,mode)
            torch.testing.assert_close(y,z,atol=1e-11,rtol=0.)
            grad = torch.autograd.grad(y.square().sum(),tuple(net.parameters()))
            reference = torch.autograd.grad(z.square().sum(),tuple(net.parameters()))
            for a,b in zip(grad,reference):
                torch.testing.assert_close(a,b,atol=1e-11,rtol=0.)
                self.assertGreater(a.norm().item(),1e-7)
        hard = net.compile_hard()
        self.assertFalse(list(hard.parameters()))
        torch.testing.assert_close(hard(x),z,atol=1e-11,rtol=0.)
        net.skip = False
        other = net.compile_hard()(x)
        self.assertFalse(torch.allclose(other,z))
        plain = Mosaic(hier=True,T=2,route="learned",map_seed=[99,100],library=lib).double()
        torch.testing.assert_close(other,plain(x),rtol=0.,atol=1e-11)
        torch.testing.assert_close(hard(x),z,atol=1e-11,rtol=0.)


if __name__=="__main__":
    unittest.main()
