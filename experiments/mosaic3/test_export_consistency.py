import unittest
from itertools import combinations
import numpy as np
from export_consistency import differences


class Consistency(unittest.TestCase):
    def test_pairs(self):
        rng=np.random.default_rng(890)
        for shape in [(2,2,1),(5,3,10),(20,5,7)]:
            a=rng.integers(0,5,size=shape)
            pairs=[0]*3
            change=[0]*3
            for i,j in combinations(np.ndindex(a.shape[:2]),2):
                g=0 if i[1]==j[1] else 1 if i[0]==j[0] else 2
                pairs[g]+=1
                change[g]+=int((a[i]!=a[j]).sum())
            d=differences(a)
            self.assertEqual(d["pairs"],pairs)
            self.assertEqual(d["disagree"],change)

    def test_axes(self):
        a=np.broadcast_to(np.arange(5)[None,:,None],(20,5,4))
        self.assertEqual(differences(a)["percent"],[0.,100.,100.])
        self.assertEqual(differences(a.transpose(1,0,2))["percent"],[100.,0.,100.])
        self.assertEqual(differences(a*0)["percent"],[0.,0.,0.])
        self.assertRaises(ValueError,differences,a[:1])
