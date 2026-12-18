from copy import deepcopy
import json
import math
import unittest

from .final18 import summarize
from .freeze18 import freeze
from .queue18 import fragment


def fixture():
    frozen = freeze([dict(variant='narrow', lr=.0005), dict(variant='bank:matrix', lr=.0005)],
                    {'mosaic18/train.py': 'a'*64})
    contrast = {k: frozen[k] for k in ('baseline', 'candidate', 'pairs')}
    scores = {}
    for i, (base, bank) in enumerate(frozen['pairs'].values()):
        for name, delta in [(base, 0), (bank, (i-2)*.06)]:
            docs = [dict(doc_id=j, tokens=n, nll_sum=(4+j*.001+delta)*n)
                    for j, n in enumerate([5400]*127 + [690241-5400*127])]
            loss = math.fsum(d['nll_sum'] for d in docs)
            scores[name] = dict(tokens=690241, docs=docs, nll_sum=loss, ppl=math.exp(loss/690241))
    return frozen, dict(split='sealed', contrasts=[deepcopy(contrast)], scores=scores,
                        manifest_sha256='b'*64)


class Analysis(unittest.TestCase):
    def test_stats(self):
        frozen, result = fixture()
        stats = summarize(result, frozen)
        json.dumps(stats, allow_nan=False)
        for key in ['delta_pct', 'lo_pct', 'hi_pct']:
            self.assertAlmostEqual(stats['rows'][-1][key], 100*math.expm1(-.06))
        self.assertTrue(stats['thresholds']['5']['point_met'])
        self.assertFalse(stats['thresholds']['10']['point_met'])
        self.assertGreater(stats['seed_sd_pct'], 5)

    def test_pairing(self):
        frozen, result = fixture()
        result['contrasts'][0]['pairs']['180712'].reverse()
        with self.assertRaises(ValueError):
            summarize(result, frozen)
        frozen, result = fixture()
        docs = result['scores']['b180713']['docs']
        docs[0]['tokens'] -= 1
        docs[1]['tokens'] += 1
        with self.assertRaises(ValueError):
            summarize(result, frozen)

    def test_queue(self):
        frozen, _ = fixture()
        self.assertEqual([j['id'][0] for j in frozen['jobs']], list('dbbddb'))
        for j in frozen['jobs']:
            self.assertEqual(j['args'][j['args'].index('--seconds')+1], '420')
        jobs = [j for stage in ('long', 'width', 'lr', '768') for j in fragment(stage)]
        self.assertEqual(len(set(j['id'] for j in jobs)), len(jobs))
        self.assertEqual([j['id'] for j in jobs if '--probe-a' in j['args']], ['nf05', 'mf05'])
        self.assertTrue(all('180701' in j['args'] and '--save' not in j['args'] for j in jobs))


class Selection(unittest.TestCase):
    def test_interpolation(self):
        from .selection18 import bracket, flop_per_token
        self.assertEqual(bracket([(1, 5), (3, 3)], 2), (4, 1, 3))
        with self.assertRaises(ValueError):
            bracket([(1, 4)], 2)
        self.assertEqual(flop_per_token('narrow'), flop_per_token('width_bank:w512'))
        self.assertEqual(flop_per_token('bank:matrix'), flop_per_token('width_bank:w1024_untied'))
        self.assertEqual(flop_per_token('bank:matrix_gate')-flop_per_token('bank:matrix'), 6*12*1024)

    def test_decomposition(self):
        from .decompose18 import effects
        rows = [dict(run=k, axis='tokens', nll=n, cap=8192, interpolated=False)
                for k, n in zip(['n075','n05','m075','m05','mg05'], [4.,3.9,4.1,3.8,3.75])]
        d = {r['effect']:r['delta_nll'] for r in effects(rows)}
        self.assertAlmostEqual(d['xvii_contrast'], d['dense_lr'] + d['matrix_vs_dense_05'] +
                               d['gate_on_matrix_05'])
        self.assertAlmostEqual(d['lr_interaction'], -.2)

    def test_promote(self):
        from .promote18 import promote
        source = dict(variant='narrow', lr=.0005, ffn_lr=.00025, local_lr=None,
                      probe_a=True, seed=180701)
        argv = promote('tdense', source, timed=True)['args']
        self.assertIn('--ffn-lr', argv)
        self.assertNotIn('--probe-a', argv)
        self.assertNotIn('--save', argv)
        self.assertEqual(argv[argv.index('--seconds')+1], '420')
        with self.assertRaises(ValueError):
            promote('tdense', dict(source, seed=180711))

    def test_reuse(self):
        from .freeze18 import check_map
        info = dict(tile=1024, width=1024, refs={r:[2]*6 for r in 'GUD'},
                    maps=[[[i%6]*3] for i in range(12)])
        check_map('bank:matrix', info)
        for name in ('width_bank:w512', 'width_bank:w640_untied', 'narrow'):
            with self.assertRaises(ValueError):
                check_map(name, info)
        info['maps'][0][0][1] = 1
        with self.assertRaises(ValueError):
            check_map('bank:matrix', info)
