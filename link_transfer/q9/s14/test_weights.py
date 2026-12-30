"""Synthetic CPU checks for the original S14 weight encoder and branch assembly."""

import unittest

import torch
from torch.nn import functional as F

from s14_weights import (
    COLS, GROUP, ROWS, TILE_GROUPS, TILE_ROWS, TILE_VECTORS, TILES,
    Tiles, TrainBranch, fit_tiles, make_branch, pack_ids, quantize, scalar_weight, unpack_ids,
)


class WeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_code_packing(self):
        for bits in (3, 4, 5, 6, 8):
            with self.subTest(bits=bits):
                codes = (torch.arange(256) % (1 << bits)).to(torch.uint8).reshape(16, 16)
                raw = pack_ids(codes, bits)
                self.assertEqual(len(raw), 32 * bits)
                torch.testing.assert_close(unpack_ids(raw, bits, codes.shape), codes)

    def test_complex_scale_decodes_pairs(self):
        first = torch.tensor([[[1.0, 2.0]]])
        second = torch.tensor([[[3.0, -1.0]]])
        scales = torch.tensor([2.0, 3.0]).expand(1, TILE_GROUPS, 2)
        ids = torch.zeros((1, TILE_VECTORS), dtype=torch.uint8)
        tile = Tiles(first, second, scales, ids, ids)
        expected = torch.tensor([5.0, 14.0]).repeat(TILE_ROWS * COLS // 2).reshape(TILE_ROWS, COLS)
        torch.testing.assert_close(tile.decode(), expected)

    def test_fit_tile_shapes_and_error(self):
        rng = torch.Generator().manual_seed(14)
        weight = torch.randn((TILE_ROWS, COLS), generator=rng)
        for second_bits in (4, 6):
            with self.subTest(second_bits=second_bits):
                tile = fit_tiles(weight, second_bits)
                self.assertEqual(tile.first.shape, (1, 16, 2))
                self.assertEqual(tile.second.shape, (1, 1 << second_bits, 2))
                self.assertLess(int(tile.a.max()), 16)
                self.assertLess(int(tile.b.max()), 1 << second_bits)
                self.assertLess(float((tile.decode() - weight).square().mean()), 0.05)

    def test_direct_replacement_and_gradients(self):
        weight = torch.linspace(-0.125, 0.125, COLS).expand(ROWS, COLS).contiguous()
        q3, q4 = quantize(weight, 3), quantize(weight, 4)
        mask = torch.zeros(TILES, dtype=torch.bool)
        mask[2] = True
        promoted = torch.zeros(ROWS, dtype=torch.bool)
        promoted[0] = True
        # Same synthetic tile at each possible index, then make_branch takes its subset.
        tile = fit_tiles(weight[:TILE_ROWS], 4)
        candidates = Tiles(*(t.expand(TILES, *t.shape[1:]) for t in
                             (tile.first, tile.second, tile.scales, tile.a, tile.b)))
        branch = make_branch(q3, q4, promoted, mask, candidates)
        reconstructed = branch.weight()
        torch.testing.assert_close(reconstructed[8:12], tile.decode())
        torch.testing.assert_close(reconstructed[:1], scalar_weight(q4[0][:1], q4[1][:1]))
        torch.testing.assert_close(reconstructed[1:2], scalar_weight(q3[0][1:2], q3[1][1:2]))
        self.assertEqual(branch.codes.numel(), (ROWS - TILE_ROWS) * COLS)
        for train_books in (False, True):
            with self.subTest(train_books=train_books):
                trainable = TrainBranch(branch, train_books=train_books)
                inputs = torch.arange(COLS, dtype=torch.float32).reshape(1, COLS) / GROUP
                # Decoded rows are used directly inside the gate projection.
                F.silu(F.linear(inputs, trainable.records().weight()[:12])).sum().backward()
                for parameter in (trainable.complex_delta, trainable.scalar_delta):
                    self.assertTrue(parameter.grad.isfinite().all())
                    self.assertGreater(float(parameter.grad.norm()), 0.0)
                for parameter in (trainable.first_delta, trainable.second_delta):
                    if train_books:
                        self.assertGreater(float(parameter.grad.norm()), 0.0)
                    else:
                        self.assertIsNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
