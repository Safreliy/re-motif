import unittest
import torch
from torch.nn import functional as F
if __package__:
    from .local_b import LocalB, MODES
else:
    from local_b import LocalB, MODES


class TestLocalB(unittest.TestCase):
    def test_initial(self):
        x, w = torch.randn(6, 16), torch.randn(10, 16)
        for mode in MODES:
            state = torch.get_rng_state()
            op = LocalB(mode, 10, 16, 3)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            h = op.pre_d(x)
            y = op.post_d(F.linear(h, w), h)
            if mode != "perm":
                self.assertTrue(torch.equal(y, F.linear(x, w)))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                h = op.pre_d(x.bfloat16())
                self.assertEqual(op.post_d(F.linear(h, w), h).dtype, torch.bfloat16)

    def test_gradients(self):
        torch.manual_seed(7)
        for mode in MODES:
            w = torch.randn(10, 16, dtype=torch.double, requires_grad=True)
            x = torch.randn(2, 3, 16, dtype=torch.double, requires_grad=True)
            params = [w, x]
            explicit, folded = [], []
            for layer in [0, 6]:
                op = LocalB(mode, 10, 16, layer).double()
                with torch.no_grad():
                    for p in op.parameters():
                        p.normal_(std=.2)
                params.extend(op.parameters())
                h = op.pre_d(x.flatten(0, 1))
                y = op.post_d(F.linear(h, w).view(2, 3, 10), h)
                ref = F.linear(x, op.fold(w))
                torch.testing.assert_close(y, ref)
                explicit.append(y)
                folded.append(ref)
            def grads(tensors):
                return torch.autograd.grad(sum(tensors).square().sum(), params)
            torch.testing.assert_close(grads(explicit), grads(folded))

    def test_budget(self):
        for width in (512, 640, 768, 896, 1024, 1536):
            counts = dict(none=0, perm=0, diag=width+1024, diag_out=1024,
                          rank8=8*(width+1024))
            for mode in MODES:
                op = LocalB(mode, 1024, width, 0)
                n = sum(p.numel() for p in op.parameters())
                self.assertEqual(n, counts[mode])
                self.assertLess(12*n, 73425920*.01)


if __name__ == "__main__":
    unittest.main()
