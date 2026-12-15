import copy
import unittest
import torch

from .test_bank import tiny
from .packed import pack,storage
from .fuse import fuse


class TestFuse(unittest.TestCase):
    def test_local_merging_with_cross_layer_donors(self):
        m = tiny()
        routes = torch.arange(24).view(3,8)
        routes[0,1] = routes[0,3] = routes[2,6] = 2
        for gains in [None,torch.randn(3,8)]:
            shared = pack(copy.deepcopy(m),routes,gains)
            budget = storage(shared)
            merged = fuse(copy.deepcopy(shared))
            self.assertEqual(budget['within_layer_repeats'],2)
            self.assertEqual([l.intermediate.dense.out_features for l in merged.encoder.layer],[48,64,64])
            x = torch.randn(4,12,16)
            for a,b in zip(shared.encoder.layer,merged.encoder.layer):
                torch.testing.assert_close(a(x),b(x))


if __name__=='__main__':
    unittest.main()
