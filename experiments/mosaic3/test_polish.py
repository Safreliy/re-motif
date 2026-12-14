from pathlib import Path
import sys
import unittest

import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from model import Mosaic
from polish import EPS,proposals,winner,gradients,score,random_seed
import reference


class HardSteps(unittest.TestCase):
    def test_ties_and_restrictions(self):
        r = np.zeros((8,64),int)
        rng = np.random.default_rng(11)
        seen = np.zeros(512,bool)
        d = np.zeros((8,64,4))
        d[:,:,0] = -3.             # ineligible, already selected
        d[2,3,1] = -1.
        a = proposals(r,seen,rng,d)
        self.assertEqual(a.tolist(),[131]+list(range(15)))
        seen[a] = True
        self.assertEqual(proposals(r,seen,rng,d).tolist(),list(range(15,31)))
        for _ in range(16):
            b = proposals(r,seen,rng,None)
            self.assertEqual(len(set(b)),16)
            self.assertFalse(seen[b].any())
            seen[b] = True
        self.assertEqual(winner([(1,2,1,-EPS,1),(0,2,3,-EPS,3),(0,2,1,-EPS,2)]),
                         (0,2,1,-EPS,2))
        self.assertEqual(len({random_seed(s,r,k) for s in range(200,205)
                              for r in range(3) for k in range(12,16)}),60)

    def test_loss(self):
        torch.set_num_threads(1)
        x = np.random.default_rng(90).normal(size=(7,64))
        y = np.arange(7)%5
        for hier in (False,True):
            net = Mosaic(W=64,L=8,C=5,M=8,K=16,seed=93,hier=hier,route="learned")
            r = net.export(0)
            loss,d = gradients(r,x,y)
            self.assertAlmostEqual(loss,score(reference.infer(r,x),y)[0],places=10)
            selected = np.take_along_axis(d,np.asarray(r["routes"])[...,None],axis=-1)
            np.testing.assert_array_equal(selected,0)


if __name__=="__main__":
    unittest.main()
