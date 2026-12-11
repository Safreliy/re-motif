import unittest
from itertools import combinations, product

import numpy as np

from nsgraph.composition_data import PROGRAMS, make_arrays, make_data, scores


class CompositionDataTest(unittest.TestCase):
    def test_isolation_and_coverage(self):
        for seed in (0, 700, 701, 702, 703):
            with self.subTest(seed=seed):
                self.check_split(make_arrays(seed))

    def check_split(self, splits):
        self.assertEqual(set(splits), {"train", "val", "test", "ood"})
        all_sites = []
        programs = {}
        for name, (x, y) in splits.items():
            n = 32768 if name == "train" else 4096
            self.assertEqual(x.shape, (n, 32))
            self.assertEqual(y.shape, (n, 4))
            self.assertTrue(np.isfinite(y).all())
            sites = x[:, :20].reshape(n, 5, 4)
            all_sites.append(sites.reshape(-1, 4))
            tags = x[:, 20:].reshape(n, 3, 4)
            p = tags.argmax(axis=-1)
            np.testing.assert_array_equal(tags, np.eye(4)[p])
            np.testing.assert_array_equal(y, scores(sites, p))
            distinct, counts = np.unique(p, axis=0, return_counts=True)
            self.assertLessEqual(counts.max() - counts.min(), 1)
            programs[name] = set(map(tuple, distinct))
            for i, j in combinations(range(3), 2):
                self.assertEqual({(a[i], a[j]) for a in programs[name]},
                                 set(product(range(4), repeat=2)))
        sites = np.concatenate(all_sites)
        self.assertEqual(len(np.unique(sites, axis=0)), len(sites))
        self.assertEqual(programs["train"], programs["test"])
        self.assertEqual(programs["train"], programs["val"])
        expected = set(product(range(4), repeat=3))
        self.assertEqual(programs["ood"], {p for p in expected if sum(p) % 4 == 0})
        self.assertEqual(programs["train"], expected - programs["ood"])

    def test_semantic_separation(self):
        # A shared witness distinguishes every pair of ordered programs.
        site = np.array([[[0.15, -0.7, 0.37, 1.17]]])
        y = scores(np.tile(site, (64, 5, 1)), PROGRAMS)
        d = np.linalg.norm(y[:, None] - y, axis=-1)
        self.assertGreater(d[np.triu_indices(64, 1)].min(), 1e-4)

    def test_paired_data_and_independent_streams(self):
        import torch
        state = torch.random.get_rng_state()
        a = make_data(33, 321, 157)
        b = make_data(33, 321, 157)
        c = make_data(33, 123, 157)
        for name in a:
            for i in range(2):
                self.assertEqual(a[name][i].dtype, torch.float32)
                self.assertTrue(torch.equal(a[name][i], b[name][i]))
                if name != "train":
                    self.assertTrue(torch.equal(a[name][i], c[name][i]))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertFalse(torch.equal(a["test"][0], make_data(34, 321, 157)["test"][0]))
