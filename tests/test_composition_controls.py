import unittest

import torch
from torch import nn

from nsgraph.composition_controls import DenseControl


class ControlsTest(unittest.TestCase):
    def test_nearest_width_and_forward_budget(self):
        for target in (9701, 14528, 62203, 180000):
            model = DenseControl(32, 4, target)
            h = model.hidden_dim
            total = sum(p.numel() for p in model.parameters())
            self.assertLess(abs(total - target), target * 0.02)
            self.assertEqual(abs(total - target),
                             min(abs(w*w + 38*w + 4 - target) for w in range(1, 500)))
            operations = []
            for layer in model.modules():
                if isinstance(layer, nn.Linear):
                    layer.register_forward_hook(
                        lambda m, inputs, outputs: operations.append(inputs[0].size(1) * outputs.size(1)))
            y = model(torch.randn(7, 32))
            self.assertEqual(y.shape, (7, 4))
            self.assertEqual(sum(operations), model.macs())
            self.assertEqual(model.macs(), total - 2*h - 4)
            y.square().sum().backward()
            for p in model.parameters():
                self.assertGreater(p.grad.norm().item(), 0)

    def test_reference_field_controls(self):
        from tile_graph import TileGraph
        shared = TileGraph(8, 12, 16, copies=2)
        homogeneous = TileGraph(8, 12, 16, copies=2, homogeneous=True)
        untied = shared.untied()

        def count(model):
            return sum(p.numel() for p in model.parameters())

        self.assertEqual(count(shared), count(homogeneous))
        self.assertLess(count(shared), count(untied))
        self.assertEqual(shared.macs, homogeneous.macs)
        self.assertEqual(shared.macs, untied.macs)
        self.assertEqual(shared.placements, homogeneous.placements)
        target = count(shared) + count(nn.Linear(32, 192)) + count(nn.Linear(192, 4))
        self.assertLess(abs(count(DenseControl(32, 4, target)) - target), 0.01 * target)
