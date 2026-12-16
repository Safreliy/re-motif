import unittest
from copy import deepcopy
from math import log1p
if __package__:
    from .test_campaign import scores
    from .test_cohort import sample
    from .probes import check_interventions
else:
    from test_campaign import scores
    from test_cohort import sample
    from probes import check_interventions


def fixture():
    run = sample('evolution',101,.0015,3.)
    run['config']['evolution'] = dict(rule='loss')
    base = scores(321863,3.,60)
    run['docs'] = deepcopy(base['docs'])
    edges = [dict(parent=i,site=i,child=8+i,step=1024*(i+1)) for i in range(2)]
    actions = [dict(edge,**{op:scores(321863,3+log1p(change),60) for op,change in
                            [('prune',.01),('merge',.02),('swap',.03)]}) for edge in edges]
    record = dict(seed=101,steps=4096,lr=.0015,split='dev',rule='loss',
                  data_sha256=run['data'],baseline=base,interventions=actions)
    return record,run,edges


class Intervention(unittest.TestCase):
    def test_operations(self):
        record,run,edges = fixture()
        cases = check_interventions(record,run,edges)
        self.assertEqual(len(cases),6)
        self.assertAlmostEqual(cases[9,'swap']['ppl']/run['ppl'],1.03)
        record['interventions'][1]['site'] = 7
        with self.assertRaisesRegex(ValueError,'lineage'):
            check_interventions(record,run,edges)

    def test_same_total_different_articles(self):
        record,run,edges = fixture()
        docs = record['baseline']['docs']
        docs[0]['nll_sum']+=1
        docs[1]['nll_sum']-=1
        with self.assertRaisesRegex(ValueError,'baseline'):
            check_interventions(record,run,edges)

    def test_different_lengths(self):
        record,run,edges = fixture()
        docs = record['interventions'][0]['merge']['docs']
        docs[0]['n_tokens']+=1
        docs[1]['n_tokens']-=1
        with self.assertRaisesRegex(ValueError,'lengths'):
            check_interventions(record,run,edges)
