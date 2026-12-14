import sys
from pathlib import Path
import unittest

import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from address_head import Readout
from address_results import static
from head_bits import MODES,budget,pack,unpack
from model import Mosaic


class V08Packet(unittest.TestCase):
    def test_roundtrip(self):
        torch.set_num_threads(1)
        x = torch.randn(2,21,64,generator=torch.Generator().manual_seed(655))
        labels = [[1,2,3,4,5],[20,21,22,23,24]]
        for version,m,l in ((1,32,4),(2,8,8)):
            lib = Mosaic(hier=True,M=m,seed=339).library()
            for hl in (True,False):
                for mode in MODES:
                    net = Readout(lib,[55,77],hl,mode,depth=l)
                    rows = net.rows(labels)
                    buf = pack(hl,mode,lib["bank"],lib["defs"],rows,version=version)
                    self.assertEqual(len(buf)*8,budget(hl,mode,2,version)["total"])
                    self.assertEqual(buf[:4],b"AH3"+bytes([version]))
                    decoded = unpack(buf)
                    self.assertTrue(torch.equal(net.hard(x),static(decoded,x)))
                    if hl:
                        np.testing.assert_array_equal(decoded[0]["defs"],lib["defs"].numpy())
                    if mode!="fp32":
                        self.assertTrue(all(k.endswith("logits") for k,p in net.named_parameters()))


if __name__=="__main__":
    unittest.main()
