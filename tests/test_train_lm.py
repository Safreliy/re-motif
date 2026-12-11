import math
import unittest

import torch

from train_lm import evaluate, order_for


class NextByte(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.one_hot((x + 1) % 256, 256).float()


class TrainingProtocol(unittest.TestCase):
    def test_permutation_is_independent_of_model_rng(self):
        cfg = dict(seed=17, context=4, batch=3, epochs=2)
        order = order_for(31, cfg)
        torch.rand(20)
        self.assertTrue(torch.equal(order, order_for(31, cfg)))
        self.assertEqual(order.shape, (4, 3))
        for epoch in order.chunk(2):
            self.assertEqual(epoch.unique().numel(), 6)
            self.assertLess(int(epoch.max()) * 4 + 4, 31)

    def test_shift_and_padding(self):
        cfg = dict(context=4, batch=3)
        for length in (2, 5, 13, 14, 31):
            metrics = evaluate(NextByte(), torch.arange(length), cfg)
            self.assertEqual(metrics["tokens"], length - 1)
            self.assertAlmostEqual(metrics["nats"], math.log(math.e + 255) - 1, places=5)
            self.assertAlmostEqual(metrics["bpb"], math.log2(metrics["perplexity"]))
