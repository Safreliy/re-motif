"""Tests for framing, stream independence, arithmetic coding and exact restoration."""
import unittest

import numpy as np

if __package__:
    from .entropy_codec import HEADER,RAW,arithmetic,inverse,transcode
else:
    from entropy_codec import HEADER,RAW,arithmetic,inverse,transcode


class CodingTest(unittest.TestCase):
    def test_termination(self):
        rng = np.random.default_rng(1)
        for alphabet in (4,8,16):
            flat = alphabet==16
            samples = [[0],[alphabet-1],[0]*2048,list(range(alphabet))*128,
                       rng.integers(alphabet,size=513).tolist()]
            for x in samples:
                for mode in range(1,6 if flat else 4):
                    coded = arithmetic(x,alphabet,flat,mode)
                    self.assertEqual(x,inverse(coded,len(x),alphabet,flat,mode))

    def test_packet(self):
        rng = np.random.default_rng(2)
        for hierarchical in (0,1):
            for route in (0,1):
                n = 192 if hierarchical else 1024
                m = 8*hierarchical
                header = HEADER.pack(RAW,64,8,5,16,m,3,route,hierarchical,0,1,127.5,-1.,0.)
                common = rng.bytes(128+2*m)
                maps = b""
                for i in range(3):
                    maps += rng.bytes(1305)
                    maps += (bytes(n) if i==1 else rng.bytes(n))
                    maps += rng.bytes(128*route)
                original = header+common+maps
                coded,stats = transcode(original)
                self.assertEqual([r["indices"]["mode"]==0 for r in stats],[True,False,True])
                self.assertEqual(transcode(coded,True)[0],original)
                for bad in (coded[:-1],coded+b"x",coded[1:]):
                    with self.assertRaises(ValueError):
                        transcode(bad,True)


if __name__=="__main__":
    unittest.main()
