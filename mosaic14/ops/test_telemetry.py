import unittest
from telemetry import measured, phase


class Telemetry(unittest.TestCase):
    def test_clipping_and_gaps(self):
        samples=[[0,0,10,100],[2,100,11,300],[10,0,12,100],[12,100,13,300]]
        a=measured([(1,11)],samples)
        self.assertEqual(a['covered_s'],2)
        self.assertEqual(a['busy_s'],1)
        self.assertAlmostEqual(a['energy_Wh'],400/3600)
        self.assertEqual(a['max_device_MiB'],12)
        self.assertEqual(a['samples'],2)

    def test_adjacent(self):
        samples=[[0,0,10,0],[4,100,11,100]]
        result=measured([(0,1),(1,4)],samples)
        self.assertAlmostEqual(result['busy_s'],2)
        self.assertEqual(result['covered_s'],4)

    def test_missing(self):
        a=measured([(0,1)],[[4,90,10,100],[7,60,11,70]])
        self.assertEqual(a['covered_s'],0)
        self.assertIsNone(a['max_device_MiB'])
        self.assertEqual(phase('b_probe_101'),'diagnostics')
        self.assertEqual(phase('extra_wall_c_fixed_101'),'extra_wall')


if __name__=='__main__':
    unittest.main()
