"""Accounting and stratified family resampling regression tests."""
import unittest
from e02 import DOMAINS, LAYERS, interval, census, mac


class TestE02(unittest.TestCase):
    def families(self, n):
        return [dict(id=i, domain=DOMAINS[i%3]) for i in range(n)]

    def test_metadata(self):
        for layer in LAYERS:
            base = census(layer,'q4_0')
            adapted = census(layer,'q4_0_repair')
            mixed = census(layer,'mixed_equal')
            self.assertEqual(base['layer_bytes'],453012864)
            self.assertEqual(adapted['layer_bytes'],453764480)
            self.assertEqual(mixed['layer_bytes'],adapted['layer_bytes'])
            self.assertEqual(mixed['q5_promoted_blocks'],187904)
            self.assertEqual(mixed['quant_payload_bytes']-base['quant_payload_bytes'],751616)
            self.assertEqual(len({x['metadata_sha256'] for x in (base,adapted,mixed)}),3)

    def test_private_mask(self):
        rates = mac({'shared':{'hits':512}, 'private':{'hits':73}},64)
        self.assertEqual(rates['shared_useful'],rates['executed_per_arm'])
        self.assertEqual(rates['private_useful'],73*3*2048)
        partial = mac({'shared':{'hits':500}, 'private':{'hits':73}},64)
        self.assertEqual(partial['executed_per_arm']-partial['shared_useful'],12*8*3*2048)

    def test_strata(self):
        for n in (3,9,12,15,18):
            constant_within_domain = [[i%3] for i in range(n)]
            clusters = [[i,0,-i] for i in range(n)]
            self.assertEqual(interval(self.families(n),constant_within_domain)['ci95'],
                             None if n==3 else [1.,1.])
            self.assertEqual(interval(self.families(n),clusters)['ci95'],
                             None if n==3 else [0.,0.])

    def test_incomplete_pairs(self):
        fam = self.families(9)
        for deltas in ([[0]]*8, [[0,0]]*9, [[float('nan')]]*9):
            with self.assertRaises(ValueError):
                interval(fam,deltas)
        with self.assertRaises(ValueError):
            interval(fam[:-1]+[fam[2]],[[0]]*9)


if __name__ == '__main__':
    unittest.main()
