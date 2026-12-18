"""Integration test using the C bank with small d and real channel layouts."""
import unittest

import torch

from mosaic18.width_bank import build


class TestIntegration(unittest.TestCase):
    def test_shared_adapters(self):
        x = torch.randn(2, 3, 16)
        for width in (512, 640, 768, 896, 1024, 1536):
            torch.manual_seed(180701)
            reference = build(f'w{width}', d=16)
            expected = [reference(x, i).detach() for i in range(12)]
            for suffix in ('_b_diag', '_b_diag_out', '_b_rank8', '_b_perm', '_gate'):
                torch.manual_seed(180701)
                bank = build(f'w{width}{suffix}', d=16)
                for role in 'GUD':
                    self.assertTrue(torch.equal(getattr(reference, role), getattr(bank, role)))
                opt = torch.optim.AdamW(bank.parameters(), lr=.00075)
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    outputs = [bank(x, i) for i in range(12)]
                    if step == 0 and suffix not in ('_b_perm', '_gate'):
                        torch.testing.assert_close(outputs, expected, atol=0, rtol=0)
                    torch.stack(outputs).square().mean().backward()
                    for name, p in bank.named_parameters():
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                        if step:
                            self.assertGreater(p.grad.abs().sum().item(), 0, name)
                    opt.step()


if __name__ == '__main__':
    unittest.main()
