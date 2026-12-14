"""Pairing and tie handling for attribution diagnostics."""
import unittest
import numpy as np
from export_stability import bank_summary,compare,summarize


class Stability(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(compare([1,1,1,1],[2,1,2,1]),[0.,25.])
        self.assertAlmostEqual(compare([0,3],[3,0])[0],-1.)
        self.assertEqual(compare([3,3,1],[0,1,1])[1],25.)

    def test_pair_set(self):
        def mock(rep,task):
            return dict(rep=rep,task=task,library="a",seed=200,shapley=np.eye(8)[task-16],
                        count=np.eye(8)[rep],n=500,seconds=0.,hash_matches=True)
        group=[mock(rep,task) for rep in range(5) for task in range(16,20)]
        s=bank_summary(group)
        self.assertAlmostEqual(s["shapley_within_correlation"],1.)
        self.assertAlmostEqual(s["shapley_between_correlation"],-1/7)
        self.assertEqual(s["shapley_within_same_top"],100.)
        self.assertEqual(s["count_between_same_top"],0.)
        self.assertEqual(s["frequency_value_same_top"],20.)
        self.assertAlmostEqual(s["most_frequent"],.2)
        summary=summarize([dict(d,seed=z) for z in range(200,220) for d in group])
        self.assertEqual(summary["predictions"],51200000)
        self.assertEqual(summary["all"]["shapley_gap_same_top"]["lo"],100.)
        with self.assertRaises(ValueError):bank_summary(group[1:])


if __name__=="__main__":
    unittest.main()
