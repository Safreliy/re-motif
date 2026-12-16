"""Run from mosaic13 with python -m unittest -v test_hierarchy."""
import unittest
from collections import Counter

import torch
from torch.nn import functional as F

if __package__:
    from .hierarchy import build_graph, mine, expand, Hierarchy
else:
    from hierarchy import build_graph, mine, expand, Hierarchy


class GrammarTest(unittest.TestCase):
    def test_balanced(self):
        for dims in ((6,4,8), (6,4,12), (8,8,16), (9,6,18)):
            rows = build_graph(*dims)
            flat = build_graph(*dims, flat=True)
            self.assertEqual(expand(mine(rows)), rows)
            self.assertEqual(expand(mine(flat)), flat)
            self.assertEqual(list(map(Counter, zip(*rows))), list(map(Counter, zip(*flat))))
            self.assertLess(len(mine(rows)['sequential']), len(mine(flat)['sequential']))
            for row in rows+flat:
                self.assertEqual(len(set(row)), dims[1])

    def test_reference(self):
        rows = build_graph(6,4,8)
        self.assertEqual(mine(rows)['parallel_uses'], [3]*4)
        self.assertEqual(mine(rows)['sequence_uses'], [2,2,1,1])
        self.assertEqual(mine(build_graph(6,4,8,True))['sequence_uses'], [1]*6)

    def test_reject_invalid(self):
        for dims in ((5,4,12), (6,3,9), (6,4,10)):
            with self.assertRaises(ValueError):
                build_graph(*dims)


class Expanded(torch.nn.Module):
    """Unfused reference without Bank.forward, sharing the exact primitive tensors."""
    def __init__(self, ffn):
        super().__init__()
        self.bank = ffn.bank
        self.stage_skip = ffn.stage_skip
        self.g = ffn.graph()["grammar"]

    def forward(self, x, layer):
        def parallel(branch, z):
            terms = []
            for i in self.g['parallel'][branch]:
                a, b = F.linear(z, self.bank.up[i]).chunk(2, -1)
                terms.append(F.linear(F.silu(a)*b, self.bank.down[i]))
            return sum(terms)
        first, second = self.g['sequential'][self.g['roots'][layer]]
        y = parallel(first, x)
        if self.stage_skip:
            y = y + x
        return parallel(second, y * (y.square().mean(-1, keepdim=True)+1e-6).rsqrt())


class ExecutionTest(unittest.TestCase):
    def test_dense_scale(self):
        if __package__:
            from .model import Model, Config
        else:
            from model import Model, Config
        for kind in ("hier","flat"):
            torch.manual_seed(17)
            original = Model(Config(kind=kind))
            torch.manual_seed(17)
            cfg = Config(kind=kind, stage_scale="dense")
            controlled = Model(cfg)
            self.assertEqual(controlled.graph()["stage_scale"], "dense")
            self.assertEqual(controlled.budget(), original.budget())
            for name, p in original.state_dict().items():
                q = controlled.state_dict()[name]
                expected = p * (1/12)**0.5 if name == "ffn.bank.down" else p
                self.assertTrue(torch.equal(q, expected), name)
            self.assertAlmostEqual(float(controlled.ffn.bank.down.detach().std()), 1/96, delta=.0001)

    def test_model(self):
        if __package__:
            from .model import Model, Config
        else:
            from model import Model, Config
        budgets = []
        for kind, skip in (('hier', False), ('flat', False), ('hier', True), ('flat', True)):
            torch.manual_seed(13)
            cfg = Config(vocab=128, d=32, heads=2, seq=12, layers=6,
                         hidden=64, blocks=8, ports=4, kind=kind)
            cfg.stage_skip = skip
            model = Model(cfg).double()
            self.assertEqual(model.graph().get("stage_skip", False), skip)
            self.assertIsInstance(model.ffn, Hierarchy)
            budgets.append(model.budget())
            ids = torch.randint(128, (3, 12))
            params = list(model.parameters())
            y = model(ids)
            probe = torch.randn_like(y) / y.numel()**0.5
            grads = torch.autograd.grad(y, params, probe)
            model.ffn = Expanded(model.ffn)
            ref = model(ids)
            refs = torch.autograd.grad(ref, params, probe)
            torch.testing.assert_close(y, ref, atol=1e-10, rtol=1e-9)
            for grad, expected in zip(grads, refs):
                torch.testing.assert_close(grad, expected, atol=1e-10, rtol=1e-9)
            for p in model.ffn.bank.parameters():
                grad = grads[next(i for i, param in enumerate(params) if param is p)]
                self.assertTrue((grad.abs().sum((1,2)) > 0).all())
        for budget in budgets[1:]:
            self.assertEqual(budget, budgets[0])


if __name__ == "__main__":
    unittest.main()
