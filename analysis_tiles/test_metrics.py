import unittest

from .metrics import compare


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.source = dict(run_id="a", seed=1, data_seed=2, batch_seed=3, steps=4, batch_size=5,
                           source_sha256={}, optimizer="Adam", n_train=20, n_eval=10, dim=4,
                           device="cuda", lr=.001, data_sha256="abc", batch_sha256="def",
                           val_mse=1, test_mse=2, ood_mse=3, params=10, macs=20, train_s=15,
                           peak_allocated_bytes=100)
        self.variant = dict(self.source, run_id="b", test_mse=1, ood_mse=5, params=15)
        self.groups = {"A": {1: self.source}, "B": {1: self.variant}}

    def test_direction(self):
        pairs, summary = compare(self.groups, "A", "B")
        self.assertEqual(pairs[0]["params_ratio"], 1.5)
        self.assertEqual(summary["test_mse"], -1)
        self.assertEqual(summary["ood_mse"], 2)
        self.assertEqual(summary["ood_mse_wins"], 0)

    def test_batch_mismatch(self):
        self.variant["batch_sha256"] = "altered"
        with self.assertRaises(ValueError):
            compare(self.groups, "A", "B")

    def test_missing_seed(self):
        del self.groups["A"][1]
        with self.assertRaises(ValueError):
            compare(self.groups, "A", "B")
