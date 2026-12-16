import unittest
import numpy as np
if __package__:
    from .pair_native import compare, interpolate
else:
    from pair_native import compare, interpolate


class PairTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(seed=1,name="a",times=np.array([1.,2.]),tokens=40,
                      settings=("hash",[1,2]),params=10,model={"kind":"shared"},
                      losses=np.array([[2.,4.],[1.,2.]]))
        self.b = dict(self.a,name="b",times=np.array([.75,1.5]),
                      losses=np.array([[3.,6.],[1.5,3.]]))

    def test_interpolation(self):
        np.testing.assert_allclose(interpolate(self.a,1.5),[1.5,3.])
        report=compare([(self.a,self.b)],100)
        self.assertEqual(report["equal_time"]["document_ci_pct"],[0.,0.])
        self.assertAlmostEqual(report["equal_tokens"]["delta_pct"],100*np.expm1(-.5))
        self.assertIsNone(report["equal_tokens"]["seed_sd_pp"])

    def test_incompatible(self):
        for bad in (dict(seed=2),dict(settings=("other",[1,2])),
                    dict(times=np.array([.25,.5]))):
            with self.assertRaises(ValueError):
                compare([(self.a,dict(self.b,**bad))],100)
        with self.assertRaises(ValueError):
            compare([(self.a,self.b)]*2,100)
