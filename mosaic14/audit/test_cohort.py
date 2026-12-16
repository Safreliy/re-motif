import math
import unittest

if __package__:
    from .cohort import MAIN, best, compare, sensitivity, seed_deltas, groups, overview, tuned_index
else:
    from cohort import MAIN, best, compare, sensitivity, seed_deltas, groups, overview, tuned_index


def sample(model, seed, lr, nll, wall=0):
    cfg = dict(model={'kind':model},seed=seed,lr=lr,batch=32,steps=4096,wall_s=wall)
    return dict(config=cfg,seq=256,wall=wall,seed=seed,nll=nll,ppl=math.exp(nll),
                tokens=4096*8192,speed=700000,seconds=48,overrun_s=0,repeated=0,data='synthetic',
                docs=[dict(n_tokens=10,nll_sum=nll*10)],budget=dict(params=3804416))


def dataset():
    data = {f'{m}_197_{lr}':sample(m,197,lr,3+lr) for lr in (.0015,.003)
            for m in ('hier_both','flat_both','a_layer_norm','b_mixed','c_slow','c_fixed')}
    for seed in MAIN:
        data[f'h{seed}'] = sample('hier_both',seed,.0015,3+.001*seed)
        data[f'f{seed}'] = sample('flat_both',seed,.0015,3.2+.001*seed)
    return data


class Cohort(unittest.TestCase):
    def test_strict(self):
        data=dataset()
        self.assertEqual(best(tuned_index(data)[1]),'a_layer_norm')
        cohorts, other = groups(data)
        self.assertFalse(other)
        self.assertEqual(len(overview(cohorts[0])),2)
        result = compare(cohorts[0])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][2],'-18.127')
        self.assertEqual(result[0][5],'6/6')

    def test_missing_or_different_lr(self):
        data=dataset()
        data['h101']['config']['lr'] = .003
        data['h101wall'] = sample('hier_both',101,.0015,3.,48)
        data['h101wall']['config']['warmup'] = 204
        cohorts,other = groups(data)
        self.assertEqual(other,['h101'])
        self.assertFalse(compare(cohorts[0]))
        self.assertEqual(seed_deltas(cohorts[0])[0][2],"—")
        self.assertEqual(len(overview(cohorts[48])),1)
        self.assertEqual(overview(cohorts[48])[0][-4:], ['—']*4)
        self.assertNotIn('—',overview(cohorts[0])[0][-4:])

    def test_large(self):
        data = dataset()
        for name in ('hier_both','flat_both'):
            for seed,lr in ((197,.0015),(197,.003),(101,.0015),(113,.0015),(127,.0015)):
                r = sample(name,seed,lr,3+lr)
                r['config']['model'].update(d=384,seq=512,heads=6,hidden=1152)
                r['config']['batch'] = 16
                r['seq'] = 512
                data[f'large_{name}_{seed}_{lr}'] = r
        cohorts, other = groups(data)
        self.assertEqual(len(other),2)
        self.assertEqual(compare(cohorts['large'],MAIN[:2])[0][5],'0/2')
        self.assertEqual(len(cohorts[0]['hier_both']),6)

    def test_duplicate(self):
        data=dataset()
        data['extra'] = data['h113']
        with self.assertRaises(ValueError):
            groups(data)


if __name__ == '__main__':
    unittest.main()


class Sensitivity(unittest.TestCase):
    def test_flip_and_incomplete(self):
        group = groups(dataset())[0][0]
        self.assertEqual(sensitivity(group)[0][-1], 'нет')
        group['hier_both'][101]['nll'] += 1.1
        row = sensitivity(group)[0]
        self.assertEqual(row[-2:], ['101', 'да'])
        self.assertEqual(row[3], '-18.127')
        self.assertEqual(row[4], '+2.020')
        del group['flat_both'][113]
        self.assertEqual(sensitivity(group), [])

    def test_direction(self):
        if __package__:
            from .cohort import direction
            from .report import hierarchy_summary
        else:
            from cohort import direction
            from report import hierarchy_summary
        for seed,docs,expected in [((-1,-.0001),(-1,-.5),'ниже'),
                                   ((-1,0),(-1,-.5),'неясно'),
                                   ((.2,1),(0,1),'неясно'),
                                   ((.2,1),(.0001,1),'выше')]:
            self.assertEqual(direction(dict(seed_ci_pct=seed,doc_ci_pct=docs)),expected)
        rows = compare(groups(dataset())[0][0])
        self.assertEqual(rows[0][6],'ниже')
        self.assertIn('PPL ниже при сравнении с flat_both (-18.127%)',hierarchy_summary(rows))


class Restoration(unittest.TestCase):
    def test_restoration_excludes_reserve_and_rejects_substitution(self):
        if __package__:
            from .report import primary_groups, dev_minima
        else:
            from report import primary_groups, dev_minima
        data = dataset()
        data['extra_duplicate_101'] = data['h101']
        group = primary_groups(data)[2][0]
        self.assertEqual(set(group),{'hier_both','flat_both'})
        rows = [dict(run=name+'_101',dev_nll=r[101]['nll'],dev_ppl=r[101]['ppl'])
                for name,r in group.items()]
        self.assertEqual(len(dev_minima(group,rows)),2)
        for bad in (rows[:1],rows[:1]*2,[rows[0],dict(rows[1],dev_ppl=1)]):
            with self.assertRaises(ValueError):
                dev_minima(group,bad)
        group['flat_both'].pop(163)
        with self.assertRaises(ValueError):
            dev_minima(group,rows)
