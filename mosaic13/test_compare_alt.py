import json
from pathlib import Path
import unittest

import numpy as np

if __package__:
    from .compare_alt import verify_maps, compare, SEEDS
else:
    from compare_alt import verify_maps, compare, SEEDS


class AltTest(unittest.TestCase):
    def test_registered_maps(self):
        here = Path(__file__).parent
        source = json.loads((here/"motif_selection.json").read_text())
        alt = json.loads((here/"motif_alt.json").read_text())
        verify_maps(source,alt)
        alt["model_patch"]["motif_routes"][1][2] = 6
        with self.assertRaisesRegex(ValueError,"matrix"):
            verify_maps(source,alt)

    def test_split_and_interpolation(self):
        runs = {}
        for seed in SEEDS:
            runs["auto",seed] = dict(settings=(None,[10,20]),times=np.array([1.,3.]),
                                     losses=np.array([[2.,80.],[2.,60.]]))
            runs["alt",seed] = dict(settings=(None,[10,20]),times=np.array([1.,2.]),
                                    losses=np.array([[10.,80.],[10.,70.]]))
        stats = compare(runs,"auto","alt",[1])
        self.assertEqual(stats["tokens"],20)
        self.assertEqual(stats["equal_time"]["geometric_ratio"],1.)
        self.assertAlmostEqual(stats["equal_tokens"]["geometric_ratio"],np.exp(-.5))


if __name__=="__main__":
    unittest.main()
