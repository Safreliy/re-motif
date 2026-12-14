"""Rotation and grouping tests for the validation-only donor experiment."""
import unittest
import numpy as np
from export_rewire import MODES,choice,summarize


class DonorTest(unittest.TestCase):
    def test_assignment(self):
        x=np.arange(4*3*8*64).reshape(4,3,8,64)
        for r in range(3):
            same=choice(x,201,r,"same")
            other=choice(x,201,r,"other")
            shuffled=choice(x,201,r,"shuffled")
            np.testing.assert_array_equal(same,x[:,(r+1)%3])
            np.testing.assert_array_equal(np.sort(shuffled),same)
            for task in range(4):
                np.testing.assert_array_equal(other[task],same[(task+r+1)%4])
                self.assertFalse(np.array_equal(same[task],shuffled[task]))
            self.assertIsNone(choice(x,201,r,"initial"))

    def test_summary(self):
        records=[]
        for seed in range(200,210):
            trials=[]
            for rep in range(3):
                row={mode:dict(correct=[50+(rep+1 if mode=="same" else 0)]*4) for mode in MODES}
                trials.append(row)
            records.append(dict(seed=seed,steps=3000,seconds=1,ids=list("abcd"),n=[100]*4,trials=trials))
        out=summarize(records)
        d=out["effects"]["same-other"]
        self.assertEqual(d["crossed"]["mean"],2.)
        self.assertEqual(d["banks"]["se"],0.)
        self.assertEqual(d["crossed"]["margins"]["rep"],[1.,2.,3.])
        records[-1]["n"][0]=99
        with self.assertRaises(ValueError):summarize(records)


if __name__=="__main__":
    unittest.main()
