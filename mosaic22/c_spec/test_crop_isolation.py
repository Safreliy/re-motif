"""CPU checks for the independent retained-state selection and comparison gate."""
from types import SimpleNamespace
import unittest

import torch

from mosaic22.c_spec.crop_isolation import capture, compare, compare_fingerprints, fingerprints


class CropIsolationTest(unittest.TestCase):
    def states(self, rejected):
        retained, initial = 9, 8
        length = retained + rejected
        layers = []
        ratios = {}
        for li in range(40):
            if li % 4 == 3:
                ratios[li] = 4
                kv = torch.arange(length).reshape(1, 1, length, 1)
                pool = torch.tensor([[[7.0], [8.0], [90.0 if rejected else 30.0]]])
                raw = torch.arange(20, 24).reshape(1, 1, 4, 1)
                tail = torch.tensor([[[20], [0], [0], [0]]])
                history = {"indexer": [(4, torch.arange(initial, length + 1)[None], raw)]}
                layer = SimpleNamespace(
                    keys=kv, values=kv * 2, compressed_states={"indexer": pool},
                    compression_tails={"indexer": tail}, compression_history=history,
                )
            else:
                conv = {0: torch.arange(length)[None, None, :]}
                if li == 1:
                    conv.update({1: conv[0] + 1, 2: conv[0] + 2})
                conv = {key: value[..., -(3 + rejected):] for key, value in conv.items()}
                layer = SimpleNamespace(
                    conv_states=conv, conv_kernel_size={key: 3 for key in conv},
                    is_conv_states_initialized={key: True for key in conv},
                    recurrent_states={0: torch.tensor([float(length)])},
                    is_recurrent_states_initialized={0: True},
                    recurrent_states_history={0: [torch.tensor([float(n)]) for n in range(initial, length)]},
                    cumulative_length_linear=torch.tensor(length),
                )
            layer.get_seq_length = lambda: length
            layers.append(layer)
        return SimpleNamespace(layers=layers, get_seq_length=lambda: length), ratios

    def test_selects_independent_state_and_excludes_masked_pool(self):
        block, ratios = self.states(2)
        retained, _ = self.states(0)
        expected = capture(block, ratios, 8, 1, 2)
        observed = capture(retained, ratios, 8, 1)
        result = compare(expected, observed)
        self.assertTrue(result["visible_exact"])
        self.assertEqual(result["by_field"]["qsa_masked_pools"]["max_abs_delta"], 60.0)
        self.assertEqual(result["by_field"]["ple_conv"]["exact"], 1)
        self.assertEqual(result["by_field"]["recurrent"]["exact"], 30)
        self.assertTrue(compare_fingerprints(fingerprints(expected), observed)["visible_exact"])

    def test_visible_corruption_fails_both_checks(self):
        block, ratios = self.states(2)
        retained, _ = self.states(0)
        expected = capture(block, ratios, 8, 1, 2)
        retained.layers[3].compression_tails["indexer"][0, 0, 0] = 44
        observed = capture(retained, ratios, 8, 1)
        result = compare(expected, observed)
        self.assertFalse(result["visible_exact"])
        self.assertEqual(result["by_field"]["qsa_raw_tail"]["first_difference"]["layer"], 3)
        self.assertFalse(compare_fingerprints(fingerprints(expected), observed)["visible_exact"])

    def test_wrong_boundary_is_rejected(self):
        block, ratios = self.states(2)
        with self.assertRaisesRegex(ValueError, "total cache length"):
            capture(block, ratios, 8, 2, 2)


if __name__ == "__main__":
    unittest.main()
