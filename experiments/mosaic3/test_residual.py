from pathlib import Path
import sys
import unittest

import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from residual_val import decode, initialize, payload, predict, rotate
from model import Mosaic
from residual_summary import reconstruct


class Residual(unittest.TestCase):
    def test_packets(self):
        torch.set_num_threads(1)
        base = Mosaic(hier=True,M=8,seed=449).library()
        lib = rotate(base,207)
        self.assertTrue(torch.equal(base["defs"],lib["defs"]))
        self.assertFalse(torch.equal(base["bank"],lib["bank"]))
        x = torch.randn(4,20,64,generator=torch.Generator().manual_seed(92))
        for mode in ("fixed","fp32"):
            net = initialize(207,0,lib,mode)
            for each in (True,False):
                z = predict(net,x,each)
                torch.testing.assert_close(z,predict(net,x,each,mode="hard"))
                rows,flag = decode(payload(net,lib,[list(range(5))]*4,each))
                self.assertEqual(each,flag)
                for j,r in enumerate(rows):
                    np.testing.assert_allclose(z[j].detach().numpy(),
                        reconstruct(r,x[j].numpy(),each),atol=2.e-5)
                for g in torch.autograd.grad(z.sum(),list(net.parameters())):
                    self.assertTrue(torch.isfinite(g).all() and g.abs().sum()>0)


if __name__=="__main__":
    unittest.main()
