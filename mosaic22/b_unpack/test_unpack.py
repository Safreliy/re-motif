"""CPU layout and original Group.evaluate integration checks for B-02."""
import json
from pathlib import Path
import unittest

import torch

from mosaic19.controls import packed, packed_dp
from mosaic22.b_unpack.micro import codes_fixture
from mosaic22.b_unpack.unpack import BITS, byte_equal, install


class ExactUnpackTest(unittest.TestCase):
    def test_exact_bf16_formula_every_active_precision(self):
        for bits in BITS:
            codes, data, scales = codes_fixture(bits, "cpu")
            reference = packed_dp.unpack(data, scales, bits)
            formula = (codes.float() - ((1 << (bits - 1)) - .5)) * scales.float()
            self.assertTrue(byte_equal(reference, formula.bfloat16().flatten()), bits)

    @torch.inference_mode()
    def test_only_unpack_is_patched_and_skipped_routes_do_not_call_it(self):
        lock = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
        torch.manual_seed(220202)
        gu = torch.randn(8, 256, 128).bfloat16()
        down = torch.randn(8, 128, 128).bfloat16()
        group = packed.Group(3, list(range(8)), gu, down)
        group.fill(0, gu, down)
        dp = packed.DPExperts([], [])
        dp.count = 16
        dp.groups.append(group)
        evaluate = group.evaluate.__func__
        dispatch = dp.forward.__func__
        prompt = torch.randn(2, 128).bfloat16()
        p = torch.full((2, 8), .125, dtype=torch.bfloat16)
        skipped = torch.arange(8, 16).repeat(2, 1)
        mixed = torch.tensor([[0, 1, 2, 3, 8, 9, 10, 11], [0, 2, 3, 4, 8, 9, 12, 13]])
        expected = dp(prompt, mixed, p)
        calls = []

        def observe(data, scale, bits):
            calls.append(bits)
            return packed_dp.unpack(data, scale, bits)

        with install(observe, lock):
            self.assertTrue(dp(prompt, skipped, p).count_nonzero() == 0)
            self.assertEqual(calls, [])
            self.assertTrue(byte_equal(expected, dp(prompt, mixed, p)))
            self.assertEqual(calls, [3, 3])
            self.assertIs(group.evaluate.__func__, evaluate)
            self.assertIs(dp.forward.__func__, dispatch)
        self.assertIs(packed.unpack, packed_dp.unpack)


if __name__ == "__main__":
    unittest.main()
