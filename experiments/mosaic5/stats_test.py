"""Run via python experiments/mosaic5/stats_test.py"""
from itertools import product
import unittest

import numpy as np

from stats import PRIMARY, REPS, contrast, decision, describe, matrix, weights


class TestStatistics(unittest.TestCase):
    def test_explicit_resampling(self):
        for shape in [(1, 5, 3), (8, 5, 3), (2, 1, 1)]:
            rng = np.random.Generator(np.random.PCG64(5005))
            indices = [rng.integers(n, size=(REPS, n)) if n > 1
                       else np.zeros((REPS, 1), dtype=int) for n in shape]
            cells = np.arange(np.prod(shape)).reshape(shape)**2
            w = weights(shape)
            np.testing.assert_array_equal(w.sum(1), np.full(REPS, cells.size))
            for i in (0, 123, REPS-1):
                explicit = cells[np.ix_(*(a[i] for a in indices))]
                self.assertEqual(explicit.sum(), w[i] @ cells.ravel())

    def test_crossed(self):
        data = {}
        keys = list(product(["c10all"], range(5), range(3)))
        for m, d in zip(["spatial_growth", "spatial_static", "local_growth", "local_static"],
                        [4, 2, 1, 0]):
            data[m] = {k: 40+k[1]-k[2]+d for k in reversed(keys)}
        result = matrix(data)["effects"]
        self.assertEqual(result["interaction"]["ci_adjusted"], [1., 1.])
        effect = result["growth_spatial"]
        bits = {m: {k: n for k in keys} for m, n in zip(PRIMARY, (75, 100))}
        self.assertTrue(decision(effect, "c10", bits)["accuracy"])
        self.assertTrue(decision(effect, "c10", bits)["compression"])
        for k in keys:
            data["spatial_growth"][k] -= 3
        effect = contrast(data, PRIMARY, 4)
        self.assertFalse(decision(effect, "c10", bits)["compression"])
        del data["spatial_growth"][keys[0]]
        effect = contrast(data, PRIMARY, 4)
        self.assertIsNone(effect["ci95"])
        self.assertEqual(effect["unpaired"], keys[:1])
        with self.assertRaises(ValueError):
            decision(effect, "c10", bits)

    def test_invalid(self):
        for cells in ({("c12", 0, 0): 1, ("c10all", 0, 0): 2},
                      {("c12", 1, 1): np.nan}, {}):
            with self.assertRaises(ValueError):
                describe(cells)


if __name__ == "__main__":
    unittest.main()
