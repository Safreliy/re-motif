import unittest
import torch
from .core import dispatch, forward


class Composition(unittest.TestCase):
    def test_overlaps(self):
        torch.manual_seed(19)
        x = torch.randn(9, 7, dtype=torch.double)
        w = [torch.randn(11, *s,dtype=x.dtype) for s in [(3,7),(3,7),(7,3)]]
        route = torch.rand(9,15).topk(8).indices
        p = torch.rand(9,8,dtype=x.dtype).softmax(1)
        for s in (1,2,4):
            ids = torch.randint(11,(15,s))
            c = torch.randn(15,s,dtype=x.dtype)
            if s > 1:
                ids[route[0,0],:2] = 1
                c[route[0,0],:2] = torch.tensor([1.,-1.],dtype=x.dtype)
            g,u,d = w
            def component(i,t):
                v = g[i] @ x[t]
                return d[i] @ (v.sigmoid() * v * (u[i] @ x[t]))
            target = torch.stack([sum(p[t,j]*sum(a*component(i,t)
                                  for i,a in zip(ids[e],c[e]))
                                  for j,e in enumerate(r)) for t,r in enumerate(route)])
            for mode in ('naive','union'):
                plan = dispatch(route,p,ids,c,11,mode)
                calls = sum(len(set(ids[r].flatten().tolist())) for r in route)
                self.assertEqual(len(plan[0]),calls if mode=='union' else route.numel()*s)
                torch.testing.assert_close(forward(x,w,plan),target,rtol=1e-12,atol=1e-12)

    def test_lookup(self):
        from .fused import precompute,lookup
        torch.manual_seed(1901)
        ids=torch.randint(17,(31,4))
        c=torch.randn(31,4)
        ids[0,:2]=5
        c[0,:2]=torch.tensor([-1.,1.])
        c[1]=0
        r=torch.rand(60,31).topk(8).indices
        p=torch.rand(60,8)
        p[0]=0
        actual=lookup(precompute(ids,c,17),r,p)
        expected=dispatch(r,p,ids,c,17,'union',True)
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b)

    def test_capped(self):
        from .capped import schedule
        torch.manual_seed(1901)
        r=torch.rand(32,31).topk(8).indices
        p=torch.rand(32,8)
        ids=torch.randint(17,(31,2))
        c=torch.randn(31,2)
        for cap in (None,0,12,8,6):
            b,t,a,ends=schedule(r,p,ids,c,17,cap)
            dense=torch.zeros(32,17)
            for i in range(8):
                for j in range(2):
                    dense[torch.arange(32),ids[r[:,i],j]]+=p[:,i]*c[r[:,i],j]
            if cap:
                zero=dense.abs().topk(17-cap,largest=False).indices
                dense.scatter_(1,zero,0.)
                self.assertLessEqual(t.bincount().max().item(),cap)
            torch.testing.assert_close(torch.zeros_like(dense).index_put_((t,b),a,accumulate=True),dense)
            torch.testing.assert_close(b.bincount(minlength=17).cumsum(0).int(),ends)
