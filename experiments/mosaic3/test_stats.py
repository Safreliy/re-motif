"""Run python -m unittest experiments.mosaic3.test_stats from the repo root."""
import copy
import itertools
import math
import unittest

import numpy as np
if __package__:
    from . import stats
else:
    import stats


class Inference(unittest.TestCase):
    def test_critical(self):
        for df,value in [(1,12.706204736), (2,4.302652730), (3,3.182446305), (30,2.042272456)]:
            self.assertAlmostEqual(stats.t_critical(df,.05),value,places=8)
        self.assertAlmostEqual(stats.t_critical(1,.0125),1/math.tan(.0125*math.pi/2))

    def test_crossed(self):
        a,b,c = np.indices((4,5,3))
        z = stats.interval(10*a+3*b+c,family=4)
        self.assertAlmostEqual(z['mean'],22.)
        self.assertAlmostEqual(z['se']**2,100*5/12+9*6/12+4/12)
        self.assertEqual(z['df'],2)
        self.assertGreater(z['hi_adj'],z['hi'])
        self.assertIsNone(stats.interval(np.zeros((1,1,1)))['lo'])

    def test_pairs(self):
        rows = []
        for t,s,r,m in itertools.product(range(4),range(3),range(2),stats.METHODS):
            v = dict(ff=40,fl=43,hf=44,hl=49)[m]+t+s+r
            rows.append(dict(task=t,seed=s,rep=r,method=m,phase='val',shot=20,dataset='cifar',
                             support=dict(ids_hash=(t,r)),query=dict(ids_hash=t,n=100,labels=[100,0]),
                             id=str(len(rows)),cm=[[v,100-v],[0,0]],n=100,correct=v,acc=v/100))
        comp = stats.compare(rows)
        self.assertEqual(comp['contrasts']['interaction']['mean'],2)
        self.assertEqual(comp['contrasts']['hl-ff']['lo_adj'],9)
        self.assertEqual(comp['descriptive']['topology']['mean'],4)
        self.assertRaises(ValueError,stats.compare,rows[:-1])
        self.assertRaises(ValueError,stats.compare,rows+rows[:1])
        bad = copy.deepcopy(rows)
        bad[0]['acc'] += .01
        self.assertRaises(ValueError,stats.compare,bad)
        rows[0]['support']['ids_hash'] = 'unpaired'
        self.assertRaises(ValueError,stats.compare,rows)


if __name__=='__main__':
    unittest.main()
