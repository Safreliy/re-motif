import sys
from pathlib import Path
import unittest
import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from address_head import Readout
from head_bits import MODES,pack,unpack,infer,budget
from model import Mosaic


class AddressTests(unittest.TestCase):
    def test_heads(self):
        torch.set_num_threads(1)
        lib = Mosaic(hier=True,seed=15).library()
        x = torch.randn(2,30,64,generator=torch.Generator().manual_seed(67))
        for mode in MODES:
            for hl in (True,False):
                net = Readout(lib,[5,55],hl,mode)
                pred = net(x)
                self.assertTrue(torch.equal(pred,net.hard(x)))
                if mode!="fp32":
                    self.assertTrue(all(n.endswith("logits") for n,p in net.named_parameters()))
                if mode in ("l0","ternary"):
                    pred.square().sum().backward()
                    self.assertGreater(net.code_logits.grad.norm(),0.)
                rows = net.rows([[1,2,3,4,5],[11,12,13,14,15]])
                packet = pack(hl,mode,lib["bank"],lib["defs"],rows)
                self.assertEqual(len(packet)*8,budget(hl,mode,2)["total"])
                for j,row in enumerate(unpack(packet)):
                    got = infer(row,x[j].numpy())
                    np.testing.assert_allclose(pred[j].detach().numpy(),got,atol=3e-6,rtol=0.)
                with self.assertRaises(ValueError):
                    unpack(packet[:-1])


if __name__=="__main__":
    unittest.main()
