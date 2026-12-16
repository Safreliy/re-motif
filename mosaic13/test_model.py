"""CPU invariants for the native decoder. Run python -m unittest test_model."""
import unittest
import torch
import torch.nn.functional as F

if __package__:
    from .model import Model, Config, Bank
else:
    from model import Model, Config, Bank


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(48)

    def small(self, kind, hidden=24, **kwargs):
        return Model(Config(kind=kind, d=16, heads=2, seq=12, vocab=32,
                            hidden=hidden, **kwargs))

    def test_cost(self):
        m = self.small("shared")
        b = m.budget()
        self.assertEqual(m.graph()["counts"], [3]*8)
        self.assertEqual(b["bytes"], b["params"]*4 + 24*8)
        for kind in ("tied","random","local","dense"):
            other = self.small(kind, 8 if kind == "dense" else 24)
            self.assertEqual(other.budget()["params"], b["params"])
            self.assertEqual(other.ffn.routes.tolist(), other.graph()["routes"])
        dense, separate = self.small("dense"), self.small("independent")
        self.assertEqual(dense.budget()["params"], separate.budget()["params"])
        self.assertEqual(dense.budget()["flops_per_token"], b["flops_per_token"])

    def test_causal_and_reload(self):
        ids = torch.randint(32, (2,12))
        for kind in ("shared","dense","tied","independent","local","random"):
            m = self.small(kind)
            clone = self.small(kind)
            clone.load_state_dict(m.state_dict(), strict=True)
            y = m(ids)
            torch.testing.assert_close(y, clone(ids), atol=0, rtol=0)
            torch.testing.assert_close(y[:, :6], m(ids[:, :6]))

    def test_repeated_gradient(self):
        bank = Bank(5, 16, 7).double()
        x = torch.randn(2, 3, 16, dtype=torch.double, requires_grad=True)
        ids = torch.tensor([1,0,1,2])
        captured = []
        def probe(layer, down):
            down.retain_grad()
            captured.append(down)
        y = bank(x, ids, 0, probe)
        y.square().sum().backward()
        g = captured[0].grad
        torch.testing.assert_close(bank.down.grad[1], g[0]+g[2])
        self.assertEqual(bank.up.grad[3:].count_nonzero(), 0)
        ref = []
        for j in ids:
            gate, val = F.linear(x, bank.up[j]).chunk(2, -1)
            ref.append(F.linear(F.silu(gate)*val, bank.down[j]))
        z = sum(ref)
        torch.testing.assert_close(z, y)
        variables = (x, bank.up, bank.down)
        for p, grad in zip(variables, torch.autograd.grad(z.square().sum(), variables)):
            torch.testing.assert_close(p.grad, grad)

    def test_dense_expansion(self):
        m = self.small("shared").double()
        dense = self.small("dense").double()
        dense.load_state_dict({k:v for k,v in m.state_dict().items()
                               if not k.startswith("ffn.")}, strict=False)
        with torch.no_grad():
            for row, (up, down) in zip(m.ffn.routes, dense.ffn.units):
                w = m.ffn.bank.up[row]
                u, v = w.chunk(2, 1)
                up.weight.copy_(torch.cat([u.flatten(0,1),v.flatten(0,1)]))
                down.weight.copy_(m.ffn.bank.down[row].transpose(0,1).flatten(1))
        ids = torch.randint(32,(3,11))
        torch.testing.assert_close(m(ids), dense(ids), atol=1e-11, rtol=1e-11)


if __name__ == "__main__":
    unittest.main()
