"""Mechanical checks on paired Hamming distances and macro coalescing."""
import unittest
import numpy as np
if __package__:
    from .test_export import fixture
    from .export_routes import analyze
else:
    from test_export import fixture
    from export_routes import analyze


class RouteChecks(unittest.TestCase):
    @staticmethod
    def pairs():
        for seed in range(2):
            for task in range(4):
                for rep in range(3):
                    key=f"{seed}/{task}/{rep}"
                    m=fixture(l=2,w=16)
                    m["defs"][:]=[[0,1],[2,3]]
                    m["indices"][:]=task
                    m["routes"][:]=task
                    m["initial_routes"]=np.zeros((2,16),int)
                    m["id"]=key
                    yield dict(id=key,seed=seed,task=task,rep=rep,method="hl"),m

    def test_paired(self):
        item=analyze(self.pairs(),["hl"],True)["hl"]
        self.assertEqual(item["gap_change_across_banks"]["mean"],100.)
        self.assertEqual(item["mean"]["initial"]["between"],0.)
        self.assertEqual(item["mean"]["addresses"]["types"],4.)
        self.assertEqual(item["mean"]["reuse"]["types"],1.)
        self.assertEqual(item["mean"]["reuse"]["all_tasks"],1.)

    def test_checks(self):
        p=list(self.pairs())
        with self.assertRaises(ValueError):
            analyze(p[:-1],["hl"],True)
        p[-1][1]["initial_routes"][:]=3
        with self.assertRaises(ValueError):
            analyze(p,["hl"],True)


if __name__=="__main__":
    unittest.main()
