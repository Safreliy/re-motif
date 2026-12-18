import unittest
import torch
from torch.nn import functional as F
from . import MODES, Modulation, probe


class TestModulation(unittest.TestCase):
    def test_dense_reference(self):
        torch.manual_seed(1)
        x, g, u = [torch.randn(2, 3, n, dtype=torch.double, requires_grad=True)
                   for n in (7, 16, 16)]
        for mode, size in zip(MODES, [7, 14, 56, 8, 32, 32]):
            with self.subTest(mode=mode):
                state = torch.get_rng_state()
                m = Modulation("b_" + mode, 7, 16, 8, depth=2).double()
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                p, = m.parameters()
                self.assertEqual(p.numel(), size * 2)
                self.assertTrue(torch.equal(m(x, g, u, 1), F.silu(g) * u))
                with torch.no_grad():
                    p.normal_(std=.3)
                with probe(m) as rows:
                    actual = m(x, g, u, 1)
                self.assertEqual(rows[0]["layer"], 1)
                self.assertFalse(m._forward_hooks)
                if mode == "pre":
                    ref = F.silu(g + g*p[1,0] + p[1,1])*u
                elif mode == "post":
                    ref = (F.silu(g)*(1+p[1,0]) + p[1,1])*u
                else:
                    width = dict(layer=16, call=8, group=2, const=2)[mode]
                    z = p[1] if mode == "const" else x @ p[1].T
                    ref = F.silu(g)*u * (2 / (1 + z.exp())).repeat_interleave(width, -1)
                torch.testing.assert_close(actual, ref)
                def gradients(y):
                    return torch.autograd.grad(y.square().sum(), (x,g,u,p), allow_unused=True)
                got = gradients(actual)
                torch.testing.assert_close(got, gradients(ref))
                self.assertEqual(got[-1][0].count_nonzero(), 0)
                self.assertEqual(got[-1][1].count_nonzero(), size)

    def test_saturation(self):
        m = Modulation("const", 2, 4, 4, depth=1)
        with torch.no_grad():
            m.offset.copy_(torch.tensor([[-10.,0.,0.,10.]]))
        with probe(m) as rows:
            m(torch.ones(2), torch.ones(4), torch.ones(4), 0)
        self.assertEqual(rows[0]["saturation"], .5)
        self.assertEqual(rows[0]["token_sd"], 0)

    def test_cpu_autocast(self):
        x = torch.randn(3, 16)
        for mode in MODES:
            m = Modulation(mode, 16, 16, 8)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                h = x @ x.T.repeat(1, 6)[:, :16]
                out = m(x, h, h, 0)
            self.assertEqual(out.dtype, h.dtype)
            out.sum().backward()
            self.assertTrue(next(m.parameters()).grad.isfinite().all())

    def test_bank(self):
        from . import build
        for name in ("b_tilelayer", "b_tilecall", "b_group", "b_const", "b_pre", "b_post"):
            bank = build(name, 16, 12, 96)
            x = torch.randn(2, 3, 16)
            with probe(bank) as rows:
                bank(x, 1).sum().backward()
            self.assertEqual(len(rows), 1)
            self.assertTrue(next(bank.mod.parameters()).grad.count_nonzero())
