import unittest

from time_sensitivity import compare, linear


class SensitivityTests(unittest.TestCase):
    def test_quadratic_and_direction(self):
        slow = [(t, (4-t)**2, t, .001) for t in (1, 2, 3, 4)]
        for t in (2.25, 3.75):
            fast = [(t, 1., 4, .001)]
            forward, info = compare(slow, fast)
            reverse, _ = compare(fast, slow)
            self.assertEqual(info["slower"], "shared")
            self.assertAlmostEqual(forward["quadratic"], (4-t)**2-1.)
            for key in ("linear", "nearest", "before", "after", "quadratic", "equal_tokens"):
                self.assertAlmostEqual(forward[key], -reverse[key])
            self.assertLessEqual(forward["low"], forward["linear"])
            self.assertGreaterEqual(forward["high"], forward["linear"])

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            linear((1, 5), (2, 3), 3)
