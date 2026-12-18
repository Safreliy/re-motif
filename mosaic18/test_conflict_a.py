import unittest
import torch
from train import build_model, loss
from conflict_a import cap_sum
from probe_a import _DepthViews


class TestCap(unittest.TestCase):
    def test_cases(self):
        a = torch.tensor([3., -4., 1., 0., -1.]).view(-1, 1, 1)
        b = torch.tensor([1., 1., -1., 5., 6.]).view_as(a)
        expect = torch.tensor([4., -1., 0., 5., 1.]).view_as(a)
        torch.testing.assert_close(cap_sum(a, b), expect)

    def test_map(self):
        args = dict(d=16, hidden=48, heads=2, context=8)
        model = build_model("conflict_a:matrix", **args)
        ref = build_model("bank:matrix", **args)
        ref.ffn = _DepthViews(ref.ffn)
        x, y = torch.randint(4096, (2,2,8))
        ml = loss(model, x, y, False)
        rl = loss(ref, x, y, False)
        torch.testing.assert_close(ml, rl, atol=0, rtol=0)
        ml.backward()
        rl.backward()
        for role in "GUD":
            parts = [row[role].grad for row in ref.ffn.views.values()]
            expect = cap_sum(sum(parts[:6]), sum(parts[6:]))
            torch.testing.assert_close(getattr(model.ffn,role).grad, expect)
        torch.testing.assert_close(model.embed.weight.grad,ref.embed.weight.grad)
