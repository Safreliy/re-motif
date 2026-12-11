import unittest

from compare_lm_large import interpolate


class TimingTest(unittest.TestCase):
    points = [dict(step=i, seconds=t, lr=0.001, val=dict(bpb=b))
              for i, t, b in [(500, 10, 3), (1000, 15, 2), (1500, 25, 1)]]

    def test_interpolation_uses_time_instead_of_steps(self):
        estimate = interpolate(self.points, 18)
        self.assertEqual(estimate["step_bounds"], [1000, 1500])
        self.assertAlmostEqual(estimate["right_weight"], 0.3)
        self.assertAlmostEqual(estimate["val_bpb"], 1.7)

    def test_exact(self):
        for point in self.points:
            estimate = interpolate(self.points, point["seconds"])
            self.assertEqual(estimate["step_bounds"], [point["step"]] * 2)
            self.assertEqual(estimate["val_bpb"], point["val"]["bpb"])

    def test_no_extrapolation(self):
        for t in (9, 26):
            with self.assertRaises(ValueError):
                interpolate(self.points, t)
