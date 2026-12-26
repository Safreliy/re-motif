"""Tiny exact cases for the B/E selector and a function-preserving split."""
import unittest

import numpy as np

from gradient_probe import probe, split_factor


class GradientProbeTest(unittest.TestCase):
    def test_agreement_conflict_site_harm_stationary_and_noise(self):
        gradients = np.zeros((4, 5, 2, 2), dtype=np.float32)
        gradients[:, :, :, 0] = 1
        gradients[:, 1, 1] *= -1
        gradients[:, 3, 1] *= 1e-14
        gradients[::2, 4, 1] *= -1
        delta = np.full((4, 5, 2), -0.01, dtype=np.float32)
        delta[:3, 2, 1] = 0.02
        result = probe(gradients, delta)
        self.assertEqual([r["recommendation"] for r in result], ["tie", "split", "split", "refuse", "refuse"])
        self.assertEqual([r["status"] for r in result], [
            "stable_agreement", "stable_conflict", "site_harm", "near_zero_or_stationary",
            "unstable_or_no_joint_gain",
        ])
        self.assertEqual(result[1]["cosine"], [-1.0] * 4)
        self.assertEqual(result[3]["cosine"], [None] * 4)

    def test_site_gains_must_share_batches(self):
        gradient = np.ones((4, 1, 2, 2))
        delta = -np.ones((4, 1, 2))
        delta[0, 0, 0] = 0
        delta[1, 0, 1] = 0
        self.assertEqual(probe(gradient, delta)[0]["recommendation"], "refuse")

    def test_split_clones_the_function(self):
        factor = np.array([1, 0.25, -0.5], dtype=np.float16)
        sites = split_factor(factor)
        inp = np.array([2, 4, 6], dtype=np.float32)
        for left, site in zip((2, 3), sites):
            self.assertEqual(left * (site @ inp), left * (factor @ inp))
        self.assertFalse(np.shares_memory(*sites))


if __name__ == "__main__":
    unittest.main()
