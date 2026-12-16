import unittest
from collections import Counter
import torch
import torch.nn.functional as F
if __package__:
    from .a_configs import MODELS
    from .model import Config, Model
    from .hierarchy import expand
else:
    from a_configs import MODELS
    from model import Config, Model
    from hierarchy import expand


def make(name):
    torch.manual_seed(17)
    return Model(Config(**MODELS[name], seed=17))


class Residual(unittest.TestCase):
    def test_xiii_routes(self):
        for name, rows in [
            ('hier_both', ['0123','4567','0123','4567','0167','4523']),
            ('flat_both', ['4127','0567','0523','4523','4163','0167'])
        ]:
            m = make(name)
            r = m.graph()['routes']
            self.assertEqual(r, [list(map(int,row)) for row in rows])
            self.assertEqual(expand(m.graph()['grammar']), r)
            self.assertEqual(Counter(sum(r,[])), Counter({i:3 for i in range(8)}))

    def test_budget(self):
        for name in ['hier_both','flat_both','narrow','wide','two_stage','tied']:
            m = make(name)
            b = m.budget()
            self.assertEqual(b['params'],6163712 if name in ('wide','two_stage') else 3804416)
            self.assertEqual(b['flops_per_token'], 13110272 if name!='narrow' else 8391680)
            if name=='two_stage':
                self.assertEqual(m.ffn.routes.flatten().tolist(),list(range(24)))
            if name=='tied':
                self.assertEqual(m.ffn.routes.flatten().tolist(),[0,1]*3)

    def test_chain(self):
        a,b = [make(k).graph()['routes'] for k in ('a_repeat','a_unique')]
        self.assertEqual([len(set(map(tuple,r))) for r in [a,b]], [4,6])
        for i in (0,2):
            self.assertEqual(*[Counter(tuple(row[i:i+2]) for row in r) for r in (a,b)])

    def test_order_cross(self):
        a,b,c,d = [make(k).graph()['routes'] for k in
                   ('a_repeat','a_unique','a_unique_swap','a_repeat_swap')]
        self.assertEqual([len(set(map(tuple,r))) for r in [a,b,c,d]], [4,6,6,4])
        for i in (0,2):
            def stage(rows):
                return [tuple(row[i:i+2]) for row in rows]
            self.assertEqual(sorted([stage(a),stage(d)]),sorted([stage(b),stage(c)]))
        self.assertEqual(sorted(a), sorted(d))

    def test_scale(self):
        native = make('a_native_scale').ffn.bank
        dense = make('hier_both').ffn.bank
        self.assertTrue(torch.equal(native.up,dense.up))
        self.assertTrue(torch.equal(native.down*(1/12)**0.5,dense.down))

    def test_formula(self):
        for name in ('hier_both','flat_both','two_stage','a_gain'):
            f = make(name).ffn.double()
            def stage(x, ids):
                parts = []
                for i in ids:
                    g,v = F.linear(x,f.bank.up[i]).chunk(2,-1)
                    parts.append(F.linear(F.silu(g)*v,f.bank.down[i]))
                return sum(parts)
            x = torch.randn(2,3,256,dtype=torch.double)
            for i,row in enumerate(f.routes):
                h = x + stage(x,row[:2])
                y = stage(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-6),row[2:])
                torch.testing.assert_close(f(x,i),y,atol=1e-12,rtol=1e-11)
            sum(f(x,i).sum() for i in range(6)).backward()
            for p in f.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertTrue((p.grad.flatten(1).norm(dim=1)>0).all() if p.ndim>1 else (p.grad!=0).all())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
