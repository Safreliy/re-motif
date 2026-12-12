"""Run with python -m unittest discover -s tests -p test_neural_mosaic.py."""

import unittest

import torch

from experiments.neural_mosaic.model import ScalarMosaic


class ScalarMosaicTests(unittest.TestCase):
    def test_horizontal_overlap_activates_middle_neuron_once(self):
        model = ScalarMosaic(3, [[0, 0]], activation=torch.square)
        with torch.no_grad():
            model.weights[0].copy_(torch.tensor([[1., 2.], [3., 4.]]))
        # Tile outputs are [5, 11] and [10, 22]. The center neuron squares
        # their summed contributions. The coefficient of the center input
        # on the center neuron is the sum of two distinct tile weights.
        torch.testing.assert_close(
            model(torch.tensor([1., 2., 4.])), torch.tensor([25., 441., 484.])
        )

    def test_two_levels_match_explicit_scalar_graph(self):
        model = ScalarMosaic(4, [[0, 1, 0], [1, 0, 1]]).double()
        x = torch.randn(2, 3, 4, dtype=torch.double)
        expected = x
        for row in ((0, 1, 0), (1, 0, 1)):
            nodes = [torch.zeros_like(expected[..., 0]) for _ in range(4)]
            for left, tile in enumerate(row):
                for dst in range(2):
                    for src in range(2):
                        nodes[left + dst] += model.weights[tile, dst, src] * expected[..., left + src]
            expected = torch.stack(nodes, dim=-1).tanh()
        torch.testing.assert_close(model(x), expected)

    def test_tied_gradient_sums_placement_gradients(self):
        model = ScalarMosaic(3, [[0, 1], [1, 0], [0, 1]]).double()
        independent = model.untied()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 8)
        self.assertEqual(sum(p.numel() for p in independent.parameters()), 24)
        x = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
        other_x = x.detach().clone().requires_grad_()
        y, other_y = model(x), independent(other_x)
        torch.testing.assert_close(y, other_y, atol=0, rtol=0)
        y.sum().backward()
        other_y.sum().backward()
        torch.testing.assert_close(x.grad, other_x.grad)
        for tile in range(2):
            expected = independent.weights.grad[model.tile_types == tile].sum(dim=0)
            torch.testing.assert_close(model.weights.grad[tile], expected)
        with torch.no_grad():
            independent.weights[0, 0].zero_()
        self.assertFalse(torch.equal(independent.weights[0, 0], independent.weights[1, 1]))
        torch.testing.assert_close(independent.weights[1, 1], model.weights[0])

    def test_layout_must_match_width_and_name_each_type(self):
        for invalid in ([[0]], [[-1, 0]], [[0, 2]], [[0., 1.]], [[]], []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ScalarMosaic(3, invalid)


if __name__ == "__main__":
    unittest.main()
