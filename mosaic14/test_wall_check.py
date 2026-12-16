import math
import unittest

from wall_check import check_trace


class WallTraceTests(unittest.TestCase):
    def test_trace(self):
        peak=.0015
        trace=[[1.2,0.],[2.4,peak*.5],[25.2,peak],[48.01,peak*.55]]
        dt=check_trace(trace,peak)
        self.assertAlmostEqual(math.fsum(dt),48.01)
        for bad in ([],trace[:-1],trace+[[49.,0.]],trace[:1]+trace,
                    [[1.2,peak]]+trace[1:], trace[:-1]+[[48.,float("nan")]]):
            with self.assertRaises(ValueError):
                check_trace(bad,peak)
