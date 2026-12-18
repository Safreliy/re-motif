"""CPU checks. Run python -m unittest mosaic18.test_width_bank."""
import unittest
import torch
from mosaic18.width_bank import WIDTHS, build, layout


class WidthTests(unittest.TestCase):
    def test_budget(self):
        for width in WIDTHS:
            net = build(f"w{width}", d=7)
            stats = net.stats()
            self.assertEqual(stats["unique"], stats["active_bank"])
            self.assertEqual(stats["unique"]*1024//7, 18_874_368)
            self.assertEqual(stats["ffn_linear_train_flops_per_token"], 18*12*width*7)
            self.assertEqual(stats["expanded_bank"], stats["unique"]*width//512)
            for row in layout(width):
                for seq in row.values():
                    self.assertEqual(len(set(seq)), width//128)
            for refs in stats["refs"].values():
                self.assertGreater(min(refs), 0)
                self.assertLessEqual(max(refs)-min(refs), 1)
                self.assertEqual(sum(refs), 12*width//128)
            ids = torch.arange(12*width//128)
            for j in range(3):
                shift = 1+j*(width//128+1)
                self.assertTrue(torch.equal(net.maps[:,:,j].flatten(),
                                            (ids+ids.div(48,rounding_mode='floor')*shift)%48))

    def test_untied_and_views(self):
        for width in WIDTHS:
            torch.manual_seed(42)
            net = build(f"w{width}", d=7).double()
            state = torch.get_rng_state()
            torch.manual_seed(42)
            free = build(f"w{width}_untied", d=7).double()
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(free.stats()["unique"], net.stats()["expanded_bank"])
            x = torch.randn(12,2,3,7,dtype=torch.double)
            dy = torch.randn_like(x)

            def run(bank):
                bank.zero_grad(set_to_none=True)
                inputs = x.clone().requires_grad_()
                out = torch.stack([bank(v,i) for i,v in enumerate(inputs)])
                out.backward(dy)
                return out.detach(), inputs.grad

            expected = run(free)
            for views in (False, True):
                net.use_views = views
                torch.testing.assert_close(run(net), expected, atol=1e-11, rtol=1e-10)
                for j, role in enumerate("GUD"):
                    actual = getattr(net, role).grad
                    separate = getattr(free, role).grad
                    ref = torch.zeros_like(actual).index_add_(0, net.maps[:,:,j].flatten(), separate)
                    torch.testing.assert_close(actual, ref, atol=1e-11, rtol=1e-10)
                    self.assertTrue((actual.abs().sum((1,2))>0).all())


if __name__ == "__main__":
    unittest.main()
