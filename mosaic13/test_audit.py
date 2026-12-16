import math
import unittest

if __package__:
    from .audit import documents, interpolate, paired, check_ranks, timed_documents, dev_subset, check_learning_rate
else:
    from audit import documents, interpolate, paired, check_ranks, timed_documents, dev_subset, check_learning_rate


def sample(nll, seconds=1):
    return dict(event='dev', train_s=seconds, n_tokens=10, nll_sum=sum(nll),
                ppl=math.exp(sum(nll)/10),
                docs=[dict(id=i, n_tokens=n, nll_sum=l)
                      for i, (n, l) in enumerate(zip((1, 9), nll))])


class TestAudit(unittest.TestCase):
    def test_learning_rate(self):
        for peak in (.0015, .003):
            cfg = dict(lr=peak, steps=4096)
            for step, scale in ((1,1/204),(204,1),(2150,.55),(4096,.1)):
                check_learning_rate(cfg, dict(step=step, lr=peak*scale))
                with self.assertRaisesRegex(ValueError, 'learning rate'):
                    check_learning_rate(cfg, dict(step=step, lr=peak*scale*2))

    def test_retrieval(self):
        row = dict(ranks=[1,2,10,512]*128, r1=.25, r10=.75, mrr=(1+.5+.1+1/512)/4)
        self.assertEqual(check_ranks(row)['r1'], .25)
        for bad in (dict(r1=.5),dict(r10=.5),dict(mrr=.4),dict(ranks=[1]*511),
                    dict(ranks=[1,2,10,513]*128)):
            with self.assertRaises(ValueError):
                check_ranks(dict(row, **bad))

    def test_weights_and_pairing(self):
        a = {1: sample([1, 10]), 3: sample([2, 20])}
        b = {3: sample([2, 18]), 1: sample([1, 9])}
        a[1]['docs'].reverse()
        r = paired(a, b)
        self.assertAlmostEqual(r['ratio'], math.exp(.15))
        self.assertAlmostEqual(r['sd_log'], math.sqrt(.005))
        self.assertAlmostEqual(r['ci95'][0], 1)
        self.assertAlmostEqual(r['ci95'][1], math.exp(1.5/9))
        self.assertEqual(paired(a, a)['ci95'], [1, 1])
        with self.assertRaises(ValueError):
            paired(a, {3: b[3]})
        b[3]['docs'][0]['id'] = 7
        with self.assertRaises(ValueError):
            paired(a, b)

    def test_integrity(self):
        for key, value in [('ppl', 4), ('n_tokens', 11), ('nll_sum', float('nan'))]:
            with self.assertRaises(ValueError):
                documents(dict(sample([1, 9]), **{key: value}))
        d = sample([1, 9])
        d['docs'][1]['id'] = 0
        with self.assertRaises(ValueError):
            documents(d)

    def test_dev_subset(self):
        docs = [dict(id=i,n_tokens=1,nll_sum=10 if i<8 else 1) for i in reversed(range(60))]
        row = dict(docs=docs,n_tokens=60,nll_sum=132,ppl=math.exp(132/60))
        held = dev_subset(row,8)
        self.assertEqual(held['n_tokens'],52)
        self.assertEqual(held['ppl'],math.e)
        self.assertEqual(dev_subset(row,0)['ppl'],row['ppl'])

    def test_time(self):
        curve = [sample([3, 27]), sample([1, 9], 5)]
        mid = timed_documents(curve, 2)
        self.assertEqual(documents(mid), {0:(1,2.5),1:(9,22.5)})
        self.assertIsNone(timed_documents(curve, 0))
        self.assertEqual(timed_documents(curve, 5), curve[-1])
        self.assertEqual(interpolate(curve, 2), 2.5)
        self.assertEqual(interpolate(curve, 5), 1)
        self.assertIsNone(interpolate(curve, 0))
        self.assertIsNone(interpolate(curve, 6))
        with self.assertRaises(ValueError):
            interpolate(curve[::-1], 1)
