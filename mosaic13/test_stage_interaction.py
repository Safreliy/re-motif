import unittest
import numpy as np

if __package__:
    from .stage_interaction import interaction, paired, DISCOVERY
else:
    from stage_interaction import interaction, paired, DISCOVERY


class FactorialTest(unittest.TestCase):
    def test_additive_and_nonadditive(self):
        counts = np.array([10,90])
        native = np.tile(4.*counts,(3,1))
        cells = dict(native=native, scale=native-2, skip=native-3, both=native-5)
        self.assertEqual(interaction(cells,counts)["nats"],[0.,0.,0.])
        cells["both"][:,1] += np.array([-10.,0.,20.])
        report = interaction(cells,counts)
        self.assertEqual(report["nats"],[-.1,0.,.2])
        self.assertAlmostEqual(report["mean_nats"],1/30)

    def test_time_matching(self):
        runs = {}
        for s in DISCOVERY:
            runs["hier_both",s] = dict(times=np.array([1.,3.]),losses=np.array([[50.],[30.]]))
            runs["shared",s] = dict(times=np.array([1.,2.]),losses=np.array([[50.],[40.]]))
        result = paired(runs,"shared",np.array([10]))
        self.assertEqual(result["common_seconds"],[2.]*3)
        self.assertEqual(result["equal_time"]["geometric_ratio"],1.)
        self.assertAlmostEqual(result["equal_tokens"]["geometric_ratio"],np.exp(-1.))
        self.assertNotIn("meets_threshold",result["equal_time"])


if __name__ == "__main__":
    unittest.main()
