import unittest
import numpy as np
from .metrics import outcomes, routes


class TestMetrics(unittest.TestCase):
    def test_effect_sign(self):
        base = np.eye(3)[[1, 1, 0, 0]]
        changed = np.eye(3)[[1, 0, 1, 2]]
        y = [1, 1, 0, 1]
        d = outcomes(base, changed, y)
        self.assertEqual((d["lost"], d["gained"], d["flips"]), (2, 0, 3))
        self.assertEqual(d["damage_pp"], 50)
        self.assertAlmostEqual(d["delta_ce"], 0.5)
        self.assertAlmostEqual(outcomes(changed, base, y)["delta_ce"], -0.5)
        with self.assertRaises(ValueError):
            outcomes(base, changed, [-1]*4)

    def test_double_reference_and_shortcuts(self):
        config = dict(width=8, group=4, levels=3, inner="silu")
        defs = [dict(kind="kernel"), dict(kind="P", left=0, right=0),
                dict(kind="Q", left=1, right=0)]
        tasks = {"c": {"map": [2]*6}}
        d = routes(config, defs, tasks)["c"]
        self.assertEqual(d["by_id"]["0"]["count"], 18)
        self.assertEqual(d["by_id"]["0"]["spatial"], (4*256+2*64)*3)
        self.assertEqual(d["paths"], {"0": 6, "1": 6, "2": 6})
        for mode,expected in (("silu_p",6), ("silu_q",12)):
            partial = routes(dict(config,inner=mode),defs,tasks)["c"]
            self.assertEqual(partial["paths"],{"0":18-expected,"1":expected,"2":0})
        config["skip"] = 0.
        self.assertEqual(routes(config, defs, tasks)["c"]["paths"]["2"], 6)
        config["inner"] = "identity"
        self.assertEqual(routes(config, defs, tasks)["c"]["paths"]["0"], 6)
