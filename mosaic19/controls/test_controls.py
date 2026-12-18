import unittest
import torch
from . import metrics, predict, projected, quant_budget, shared_vectors, quant


class Smoke(unittest.TestCase):
    def test_all(self):
        torch.manual_seed(1901)
        e,m,h = 8,16,32
        ws = [torch.randn(e,m,h).bfloat16() for _ in range(3)]
        ws[-1] = ws[-1].transpose(1,2)
        ids = torch.tensor([[0,2],[1,0],[1,2],[7,2]])
        x = torch.randn(4,h).bfloat16()
        y = predict(ws,x,ids)
        for i in range(len(x)):
            for j,k in enumerate(ids[i]):
                g,u,d = [w[k] for w in ws]
                a = torch.nn.functional.silu(g@x[i])*(u@x[i])
                torch.testing.assert_close(y[i,j],d@a)
        p = torch.ones_like(ids)/2
        r = metrics(2*y,y,p,['a','a','b','b'],ids)
        self.assertEqual((r['expert_nmse'],r['moe_nmse'],r['seen']),(1.,1.,4))
        vec = shared_vectors(ws)
        full,meta = projected(ws,vec,10**7)
        self.assertEqual(meta['rank'],h)
        for a,b in zip(ws,full):
            self.assertLess(float((a-b).float().norm()/a.float().norm()),.01)
        for bits in range(1,9):
            budget = 3*e*m*h*(bits+1)//8
            _,meta = quant_budget(ws,budget,16)
            self.assertEqual((meta['base'],meta['bytes']),(bits,budget))
            self.assertFalse(quant(torch.zeros(16),bits,16).any())
        a = torch.tensor([-.75,-.25,.25,.75])
        self.assertTrue(torch.equal(quant(a,2,4),a))

    def test_allocation(self):
        import itertools
        from .allocate import allocate, cost
        torch.manual_seed(1901)
        losses = {i: torch.rand(5) for i in (0,2,3,4)}
        def objective(bits):
            return sum(float(losses[b][i]) for i,b in enumerate(bits))
        for limit in [0,20,50,72,130]:
            result = allocate(losses,limit)
            self.assertLessEqual(sum(map(cost,result)),limit)
            expected = min(objective(t) for t in itertools.product(losses,repeat=5)
                           if sum(map(cost,t))<=limit)
            self.assertEqual(objective(result),expected)

    def test_cal_size(self):
        from .cal_size import omissions, retained_weights, STEPS
        torch.manual_seed(1901)
        w = torch.randn(25,12,128).bfloat16()
        bits = [0,2,3,4,5,6]+[4]*19
        z, = retained_weights([w],bits)
        for i,q in enumerate(bits):
            expected = quant(w[i],q,128,STEPS[q]) if q else torch.zeros_like(z[i])
            self.assertTrue(torch.equal(z[i],expected))
        out = omissions(bits,torch.tensor([[0,1],[0,2]]),
                        torch.tensor([[.5,.5],[.25,.75]]),torch.ones(2,2,4),['a','b'])
        self.assertEqual((out['missed'],out['missed_energy'],out['energy']),(2,1.25,4.5))

    def test_domain_split(self):
        from .domain import subset,KEYS,SETS,TECH,BOOKS
        data = {k:torch.arange(3072).view(-1,1).to(torch.float32) for k in KEYS}
        data['doc'] = [d for d in TECH+BOOKS for _ in range(256)]
        base = {k:v[:1024] for k,v in data.items()}
        (a,*_),sa = subset(data,base,SETS['t8'])
        (b,*_),sb = subset(data,base,SETS['m8'])
        self.assertNotEqual(sa,sb)
        self.assertTrue(torch.equal(a[:1024],b[:1024]))
        self.assertTrue(torch.equal(b[1024:],data['x'][2048:]))
        data['doc'][-1]='350000'
        with self.assertRaises(AssertionError):
            subset(data,base,SETS['m8'])

    def test_floor(self):
        from .floor2 import constrained,cost,STEPS
        import itertools
        for seed in range(5):
            torch.manual_seed(seed)
            losses = {q:torch.rand(5) for q in STEPS}
            def score(bits):
                return sum(float(losses[q][i]) for i,q in enumerate(bits))
            for limit in (85,93,109,165):
                bits = constrained(losses,limit)
                best = min(score(b) for b in itertools.product(STEPS,repeat=5)
                           if sum(map(cost,b))<=limit)
                self.assertEqual(score(bits),best)
        self.assertEqual(constrained({q:torch.zeros(256) for q in STEPS}),[2]*256)
