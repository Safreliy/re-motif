"""Check packed shapes and SwiGLU plumbing without an installed CUDA driver."""
import unittest
import torch
from torch.nn.functional import linear
from mosaic19.controls.packed import DPExperts
from mosaic19.controls.packed_dp import unpack
from mosaic22.model.fused_experts import GroupFusion


class FusionTest(unittest.TestCase):
    def test_existing_group_at_all_routed_bit_widths(self):
        torch.manual_seed(2203)
        for bits in (2, 3, 4, 5, 6):
            gate_up = torch.randn(4, 1024, 2048) * 0.02
            down = torch.randn(4, 2048, 512) * 0.02
            group = DPExperts([(gate_up, down)], [bits] * 4).groups[0]
            idx = torch.tensor([2, 0])
            x = torch.randn(2, 1, 2048).bfloat16()
            calls = []

            def cpu_reference(data, scale, vector, q):
                calls.append((tuple(data.shape), tuple(scale.shape), vector.numel(), q))
                return linear(vector, unpack(data, scale, q))

            fused = GroupFusion(group, cpu_reference)
            torch.testing.assert_close(group.evaluate(idx, x), fused(idx, x), rtol=0.01, atol=0.002)
            self.assertEqual([row[2] for row in calls], [2048, 2048, 512, 512])
            self.assertEqual([row[0][0] for row in calls], [1024, 1024, 2048, 2048])
            self.assertTrue(all(row[3] == bits for row in calls))
            xx = x.expand(-1, 2, -1)
            torch.testing.assert_close(group.evaluate(idx, xx), fused(idx, xx), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
