import unittest

import torch

from .catalog import catalogue,compare,decompose


class GraphTest(unittest.TestCase):
    def test_decomposition(self):
        torch.manual_seed(19)
        b = dict(gate=torch.randn(4,6,8),up=torch.randn(4,6,8),down=torch.randn(4,8,6),
                 ids=torch.randint(4,(16,2)),coef=torch.randn(16,2))
        data = torch.randn(30,8),torch.randint(16,(30,4)),torch.rand(30,4),torch.randn(30,4,8)
        groups,cat = catalogue(b,data)
        parts = decompose(b,data,groups)
        options = '0123 1234 2345 3456 4567 0567 0167 0127'.split()
        scores = compare(cat,options,parts)
        self.assertEqual(len(scores['greedy']),8)
        for key,v in scores['astra'].items():
            s = list(map(int,key))
            err = cat['base']-sum(cat['gain'][i] for i in s)
            err += sum(cat['overlap'][i][j] for i in s for j in s if i!=j)
            self.assertAlmostEqual(err/v**2,1.,places=5)
        with self.assertRaises(ValueError):
            compare(cat,options[:1]*8,parts)
