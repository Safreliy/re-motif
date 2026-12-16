import unittest
import numpy as np

if __package__:
    from .check_stage import estimate
else:
    from check_stage import estimate


class StageTest(unittest.TestCase):
    def test_seed_and_document_conditions(self):
        n = np.arange(1,61)
        delta = np.log(.9)*np.tile(n,(3,1))
        strong = estimate(delta,n)
        self.assertAlmostEqual(strong["geometric_ratio"],.9)
        self.assertTrue(strong["meets_threshold"])
        self.assertFalse(estimate(delta/10,n)["meets_threshold"])
        delta[2] *= -.1
        self.assertFalse(estimate(delta,n)["meets_threshold"])
        unstable = np.ones((3,60))
        unstable[:,0] = -300.
        self.assertFalse(estimate(unstable,n)["meets_threshold"])

    def test_interaction(self):
        n = np.array([10,20])
        base = np.ones((3,2))*n
        effect = estimate((base*.9-base)-(base*.98-base),n)
        self.assertAlmostEqual(effect["geometric_ratio"], np.exp(-.08))


if __name__ == "__main__":
    unittest.main()
