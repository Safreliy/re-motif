import math
import unittest

import numpy as np

from mosaic8.audit.paired import compare, interval, metrics, replay, unique


class TestPaired(unittest.TestCase):
    def test_cutoffs(self):
        top = list(range(60))
        ndcg, recall = metrics(top, [0, 9, 10, 49, 50])
        expected = (1 + 1 / math.log2(11)) / sum(1 / math.log2(i) for i in range(2, 7))
        self.assertAlmostEqual(ndcg, expected)
        self.assertEqual(recall, .8)
        self.assertEqual(metrics(top, [55]), (0., 0.))

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            metrics([1] * 50, [1])
        with self.assertRaises(ValueError):
            unique([{"id": "a"}, {"id": "a"}])
        with self.assertRaises(ValueError):
            replay({"a": {}}, {"b": {}})
        with self.assertRaises(ValueError):
            replay({"a": {"pos": [1]}}, {"a": {"top": list(range(50))}}, {1})

    def test_pairing_and_weight(self):
        y = np.array([[[0., 0.], [1., 1.], [1., 1.]]])
        x = np.zeros_like(y)
        z = compare(x, np.concatenate([x, y]), ["a", "b", "b"])["ndcg10"]
        self.assertAlmostEqual(z["delta"], 1 / 3)
        self.assertEqual(z["ci95"], [0., .5])
        self.assertEqual(z["wins"], 2)
        # Opposite changes for translations within a family always cancel.
        delta = np.array([[1.], [-1.], [1.], [-1.]])
        np.testing.assert_array_equal(interval(delta, ["a", "a", "b", "b"]), [[0., 0.]])


if __name__ == "__main__":
    unittest.main()
