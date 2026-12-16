import unittest
import torch
from bench import Model, Config, cached, cache_for


class CacheTests(unittest.TestCase):
    @torch.inference_mode()
    def test_all_positions(self):
        torch.manual_seed(17)
        ids = torch.randint(0,257,(2,12))
        for kind in ("dense","shared","tied","hier","flat"):
            with self.subTest(kind=kind):
                model = Model(Config(kind=kind,d=16,layers=4,heads=2,seq=12,vocab=257,
                                     hidden=32,ports=4,blocks=8)).eval()
                ref = model(ids)
                kv = cache_for(model,2)
                torch.testing.assert_close(cached(model,ids[:,:6],kv),ref[:,5])
                for start in range(6,12):
                    torch.testing.assert_close(cached(model,ids[:,start:start+1],kv,start),ref[:,start])
