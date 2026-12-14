import unittest
import numpy as np
import codec, export, export_rate as rate


class TestRate(unittest.TestCase):
    def test_all_widths(self):
        for c in (5,10):
            x = np.random.default_rng(2).standard_normal((193,c)).astype(np.float32)
            x[:-1,0] = 0
            for bits in range(2,16):
                q = rate.quantize(x,bits)
                self.assertEqual(len(q["packed"])*8,192*c*bits)
                y = rate.dequantize(q)
                self.assertTrue(np.all(np.abs(x-y) <= q["scale"]*.5001+1e-6))
                np.testing.assert_array_equal(x[-1],y[-1])
                self.assertFalse(np.any(y[:-1,0]))

    def test_caps(self):
        h = np.random.default_rng(1).standard_normal((193,5)).astype(np.float32)
        pair = export.encode(dict(head=h),"head_only",range(5))
        versions = list(rate.versions(pair[1]))
        caps = [0,300,512,1024,1500,2000,4096]
        picked = rate.select(pair,caps)
        for cap in caps:
            fits = [b for b,t in versions if len(t)<=cap]
            if fits:
                bits,p = picked[cap]
                self.assertEqual(bits,max(fits))
                self.assertLessEqual(len(p[1]),cap)
                self.assertEqual(export.decode(*p)["head"].shape,h.shape)
            else:
                self.assertNotIn(cap,picked)


if __name__=="__main__":
    unittest.main()
