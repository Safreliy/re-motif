import json
import math
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .paired import evaluation, intervals, paired, read_run
else:
    from paired import evaluation, intervals, paired, read_run


def journal(seed, doc_losses=(3., 18.), wall=False):
    config = dict(seed=seed, batch=1, lr=.003, steps=4, model={'seq': 16}, wall_s=48 if wall else 0)
    docs = [dict(id=i, n_tokens=n, nll_sum=s)
            for i, (n, s) in enumerate(zip((1, 9), doc_losses))]
    common = dict(tokens=64, step=4, train_s=48.01 if wall else 10)
    timings = [0, 2.4, 25.2, 47.99, 48.01]
    trace = [[t, .003 * (v/.05 if v<=.05 else .55+.45*math.cos(math.pi*(v-.05)/.95))]
             for t, v in zip(timings[1:], (t/48 for t in timings))]
    return [dict(event='start', config=config, tokens=0, step=0, train_s=0,
                 data_sha256='synthetic', params=4, model_bytes=16, budget=dict(params=4, bytes=16)),
            dict(event='train', n_tokens=64, ppl=math.exp(1), nll_sum=64, peak_alloc=1,
                 lr=trace[-1][1] if wall else .0003,tokens_s=64/common['train_s'], **common),
            dict(event='dev', n_tokens=10, nll_sum=sum(doc_losses), docs=docs, trace=trace, before_last_s=47.99, overshoot_s=.01,
                 ppl=math.exp(sum(doc_losses)/10), **common),
            dict(event='end', mean_tokens_s=64/common['train_s'], prior_step_s=47.99,
                 wall_overrun_s=.01, **common)]


def load(rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'metrics.jsonl'
        path.write_text('\n'.join(map(json.dumps, rows)))
        return read_run(path)


class Analysis(unittest.TestCase):
    def test_dev_grid(self):
        from copy import deepcopy
        rows = journal(101, (10., 40.))
        rows[0]['config']['eval_every'] = 2
        with self.assertRaisesRegex(ValueError, 'dev schedule'):
            load(rows)
        train,dev = deepcopy(rows[1:3])
        for r in (train,rows[1]):
            r.update(n_tokens=32,nll_sum=32)
        for r in (train,dev):
            r.update(step=2,tokens=32,train_s=5)
        train['lr'] = .003 * .775
        rows[1:1] = [train,dev]
        self.assertIsNone(load(rows)['target_s'])
        dev.update(nll_sum=30.,ppl=math.exp(3))
        dev['docs'][1]['nll_sum'] = 20.
        self.assertEqual(load(rows)['target_s'],5)
        dev['docs'][0]['n_tokens'] += 1
        dev['docs'][1]['n_tokens'] -= 1
        with self.assertRaisesRegex(ValueError,'dev document lengths'):
            load(rows)

    def test_weighting(self):
        row = journal(101)[2]
        self.assertEqual(evaluation(row), 2.1)
        row['docs'][0]['n_tokens'] += 1
        with self.assertRaises(ValueError):
            evaluation(row)

    def test_wall(self):
        rows = journal(101, wall=True)
        self.assertEqual(load(rows)['target_s'], 48.01)
        rows[-1]['prior_step_s'] = 48
        with self.assertRaises(ValueError):
            load(rows)

    def test_wall_intermediate_log(self):
        rows = journal(101, wall=True)
        train, dev = rows[1:3]
        t, lr = dev['trace'][1]
        train.update(n_tokens=32, nll_sum=32, tokens_s=32/(train['train_s']-t))
        first = dict(train, step=2, tokens=32, train_s=t, lr=lr, tokens_s=32/t)
        rows.insert(1, first)
        load(rows)
        first['lr'] *= .9
        with self.assertRaises(ValueError):
            load(rows)
        first.update(lr=lr, train_s=t+1, tokens_s=32/(t+1))
        train['tokens_s'] = 32/(train['train_s']-t-1)
        with self.assertRaises(ValueError):
            load(rows)

    def test_bad_lr(self):
        rows = journal(101, wall=True)
        rows[2]['trace'][2][1] = .003
        with self.assertRaises(ValueError):
            load(rows)

    def test_integrity(self):
        for event, field in [(1, 'lr'), (1, 'tokens_s'), (1, 'tokens'), (1, 'n_tokens'), (2, 'nll_sum'),
                             (2, 'ppl'), (3, 'mean_tokens_s')]:
            rows = journal(101)
            rows[event][field] += 1
            with self.assertRaises(ValueError):
                load(rows)

    def test_pairs(self):
        left = [load(journal(seed)) for seed in [101, 113]]
        right = [load(journal(seed, (2., 18.))) for seed in [113, 101]]
        result = paired(left, right)
        self.assertAlmostEqual(result['delta_nll'], .1)
        self.assertEqual(result['doc_ci_pct'], [0., 100 * math.expm1(1)])
        self.assertAlmostEqual(result['seed_ci_pct'][0], result['delta_pct'])
        self.assertIsNone(paired(left[:1], right[1:])['seed_ci_pct'])
        for other in (right[:1], right * 2, [load(journal(101, wall=True)), right[0]]):
            with self.assertRaises(ValueError):
                paired(left, other)

    def test_six_seed_article_resampling(self):
        # Reference implementation resamples articles first and then pools seeds.
        import numpy as np
        counts = [1, 7, 13, 41, 79, 89, 199]
        diffs = [[((i+1)*(j+2)%11-5)*.13 for j in range(len(counts))] for i in range(6)]
        delta = [math.fsum(row)/sum(counts) for row in diffs]
        result = intervals(delta,diffs,counts)
        mean = math.fsum(delta)/6
        half = 2.570581835636305 * math.sqrt(math.fsum((v-mean)**2 for v in delta)/30)
        for actual, value in zip(result['seed_ci_pct'], (mean-half,mean+half)):
            self.assertAlmostEqual(actual, 100*math.expm1(value), places=6)
        rng = np.random.default_rng(14007)
        samples = []
        for ids in rng.integers(7,size=(10000,7)).tolist():
            total = math.fsum(row[j] for j in ids for row in diffs)
            samples.append(total/(6*sum(counts[j] for j in ids)))
        samples.sort()
        for actual, p in zip(result['doc_ci_pct'], (.025,.975)):
            i = int(p*9999)
            value = samples[i]+(samples[i+1]-samples[i])*(p*9999-i)
            self.assertAlmostEqual(actual,100*math.expm1(value), places=11)
        reverse = intervals([-v for v in delta],[[-v for v in row] for row in diffs],counts)
        for key in ('seed_ci_pct','doc_ci_pct'):
            for x,y in zip(result[key],reversed(reverse[key])):
                self.assertAlmostEqual((1+x/100)*(1+y/100),1)

    def test_seed_interval(self):
        result = intervals([.1, -.1], [[1.], [-1.]], [10])
        self.assertAlmostEqual(math.log1p(result['seed_ci_pct'][1]/100), 1.2706205)
        self.assertEqual(result['doc_ci_pct'], [0, 0])


if __name__ == '__main__':
    unittest.main()
