import math
import unittest

import torch

from evaluate_lm_overlap import evaluate_masked, target_masks


class ConstantPredictor(torch.nn.Module):
    def forward(self, x):
        logits = torch.zeros(*x.shape, 256)
        logits[..., 0] = 1
        return logits


class OverlapTests(unittest.TestCase):
    def test_shift_and_pad(self):
        mask = torch.tensor([True, False, False, True, False])
        kept, excluded = target_masks(mask, 1, 3, 1)
        self.assertEqual(kept.tolist(), [True, False, True, False])
        self.assertEqual(excluded.tolist(), [False, True, False, False])

    def test_first_byte_and_padding_do_not_affect_counts(self):
        data = torch.tensor([1, 0, 0, 1, 0, 0, 1])
        scores = evaluate_masked(ConstantPredictor(), data, data.bool(), dict(context=4, batch=1))
        self.assertEqual(scores["kept_targets"], 4)
        self.assertEqual(scores["excluded_targets"], 2)
        self.assertAlmostEqual(scores["excluded_bpb"], math.log2(255 + math.e), places=5)
        self.assertAlmostEqual(scores["kept_bpb"], math.log2(255 + math.e) - math.log2(math.e), places=5)
        self.assertAlmostEqual(scores["full_bpb"],
                               (2 * scores["kept_bpb"] + scores["excluded_bpb"]) / 3)
