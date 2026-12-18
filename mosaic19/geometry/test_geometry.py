import tempfile
import unittest
from pathlib import Path
import torch
from .core import aligned, error, fit, sparse, statistics
from .__main__ import analyze


class Check(unittest.TestCase):
    def test_geometry(self):
        torch.manual_seed(32)
        torch.set_num_threads(1)
        g,u,d = torch.randn(8,9,16),torch.randn(8,9,16),torch.randn(8,16,9)
        g[1],u[1],d[1] = g[0].flip(0),-2*u[0].flip(0),-d[0].flip(1)
        w = g,u,d
        self.assertAlmostEqual(aligned(w,0,1),1,places=5)
        x = torch.randn(96,16)
        p,ids = torch.rand(96,8).topk(3)
        docs = torch.arange(96)%4
        st = statistics(w,x,ids,p,docs,17)
        c,score = fit(st)
        self.assertAlmostEqual(float(c[0,1]),.5,places=5)
        y = (torch.nn.functional.silu(x@g.mT)*(x@u.mT))@d.mT
        union = ((ids==2)|(ids==5)).any(1)
        a,b = y[2,union],y[5,union]
        self.assertAlmostEqual(float(c[2,5]),float((a*b).sum()/b.square().sum()),places=5)
        for mp in sparse(st['gram'],torch.arange(4),4):
            approx = (y[mp['ids']]*mp['coef'][:,:,None,None]).sum(1)
            def norm(z):
                return (z.transpose(0,1)[torch.arange(96)[:,None],ids]*p[:,:,None]).norm()
            self.assertAlmostEqual(float(error(st['gram'],mp)),float(norm(y-approx)/norm(y)),places=5)
        from .projection import metrics
        from .prune import evaluate
        batch = dict(y=torch.tensor([[[2.],[1.]]]),ids=torch.tensor([[1,2]]),p=torch.tensor([[.5,.5]]),doc=["a"])
        self.assertAlmostEqual(evaluate(batch,batch,1)["nmse"],1/9)
        from .extend import compare
        res = compare(st,st,st,(4,))
        self.assertEqual(res[4]["pilot"],res[4]["full"])
        maps = {s:m for s,m in enumerate(sparse(st["gram"],torch.arange(4),4),1) if s!=3}
        r = metrics(st["gram"],st["gram"],maps,st["co"].diag())
        self.assertAlmostEqual(r["S4"],float(error(st["gram"],maps[4])),places=5)
        self.assertLessEqual(r["dense"],r["S4"]+1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            batches = [dict(doc=[f'{s}{int(i)}' for i in docs],ids=ids,p=p,x=x+s) for s in (0,1)]
            res = analyze(w,batches,'smoke',Path(tmp),Path(tmp),32,[4])
            self.assertEqual(len(res['pairs']),3)
            from .reduce import report
            self.assertEqual(len(report(Path(tmp)/"geometry_smoke.csv")),3)
