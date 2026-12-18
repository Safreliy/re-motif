import math
import unittest

from .paired import contrast, unpack


def fixture(shift):
    docs = [dict(doc_id=i, tokens=1 if i else 321804) for i in range(60)]
    for d in docs:
        d['nll_sum'] = (2 + shift + d['doc_id']/100) * d['tokens']
    return dict(docs=docs, tokens=321863, nll_sum=sum(d['nll_sum'] for d in docs), ppl=math.exp(sum(d['nll_sum'] for d in docs)/321863))


class TestPaired(unittest.TestCase):
    def test_paired(self):
        pairs = {170701: (fixture(0), fixture(-.1)), 170702: (fixture(0), fixture(.1))}
        a, b, pooled = contrast('dev', 'base', 'candidate', pairs)
        self.assertAlmostEqual(a['lo_pct'], 100*math.expm1(-.1))
        self.assertAlmostEqual(a['hi_pct'], a['lo_pct'])
        self.assertAlmostEqual(pooled['delta_pct'], 0)
        self.assertAlmostEqual(pooled['seed_sd_pct'], (b['delta_pct']-a['delta_pct'])/math.sqrt(2))
        self.assertEqual(pooled['tokens'], 643726)

    def test_bad(self):
        for key, val in [('doc_id', 1), ('tokens', 2), ('nll_sum', float('nan'))]:
            d = fixture(0)
            d['docs'][0][key] = val
            with self.assertRaises(ValueError):
                unpack(d, 'dev')

    def test_unpaired(self):
        d = fixture(0)
        for key in ('tokens', 'nll_sum'):
            a, b = d['docs'][:2]
            a[key], b[key] = b[key], a[key]
        with self.assertRaises(ValueError):
            list(contrast('dev', 'a', 'b', {1: (fixture(0), d)}))
