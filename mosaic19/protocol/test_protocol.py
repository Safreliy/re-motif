import json
import math
import unittest
from pathlib import Path
from .bootstrap import paired
from .prepare import SPLITS


class TestProtocol(unittest.TestCase):
    def test_manifest(self):
        docs = []
        for corpus, offset in (('pilot',0), ('prose',50000)):
            manifest = json.loads(Path(__file__).with_name(corpus+'.json').read_text())
            docs.extend(manifest['docs'])
            for i, name in enumerate(SPLITS, 1):
                actual = [d['id'] for d in manifest['docs'] if d['split'] == name]
                expected = [100000*i+offset+j for j in range(manifest['files'][name]['n'])]
                self.assertEqual(actual, expected)
        self.assertEqual(len(docs),164)
        for key in ('sha256', 'id', 'source', 'source_sha256'):
            self.assertEqual(len(set(d[key] for d in docs)), len(docs))

    def test_weighting(self):
        rows = [dict(id=i,domain='a',targets=n,nll_t=n,nll_s=n+i) for i,n in enumerate((1,9))]
        result = paired(rows, 100)
        self.assertAlmostEqual(result['point']['growth_pct'],100*math.expm1(.1))
        self.assertEqual(result,paired(rows[::-1],100))
        with self.assertRaises(ValueError):
            paired(rows*2)

    def test_identity(self):
        row = dict(id=1,domain='b',targets=5,nll_t=10,nll_s=10,acc_t=.4,acc_s=.4)
        result = paired([row],10)
        for k in ('growth_pct','drop_pp'):
            self.assertEqual(result['ci95'][k], [0.,0.])

    def test_teacher_kl(self):
        rows = [dict(id=i,domain='a',targets=n,nll_t=n,nll_s=n+i,
                     kl_sum_t=.5*n,kl_sum_s=.5*n+i) for i,n in enumerate((1,9))]
        result = paired(rows,100)
        self.assertAlmostEqual(result['point']['delta_kl_vs_teacher'],.1)
        for kl,pct in zip(result['ci95']['delta_kl_vs_teacher'],result['ci95']['growth_pct']):
            self.assertAlmostEqual(kl,math.log1p(pct/100))
        del rows[1]['kl_sum_s']
        with self.assertRaises(ValueError):
            paired(rows,100)
