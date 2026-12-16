"""Exercise plan shape using in-memory selections, without reading test data."""
import unittest
from unittest.mock import patch

import campaign as cp
from lock_list import expected
from extend import load


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.runs={}
        self.probes={}
        self.paths={}
        self.results={}
        def choose(names,label):
            selected={}
            for i,n in enumerate(names):
                key=n.removeprefix("large_")
                cfg=load(f"{key}_197_0.0015")
                cfg.pop("seed")
                cfg.pop("lr")
                if n.startswith("large_"):
                    cfg.update(batch=16)
                    cfg['model'].update(seq=512)
                selected[n]=dict(config=cfg,lr=.0015,mean_dev_nll={.0015:-1.0 if n==getattr(self,'best',None) else float(i)},
                                 cells=[dict(run='hier_both_197_0.0015')])
            self.results[label]=selected
            return selected

        def train(n,c):
            if n in self.runs:
                self.assertEqual(c,self.runs[n])
            self.runs[n]=c
        for name,fn in zip(('train','choose','add'),(train,choose,self.probes.__setitem__)):
            hook=patch.object(cp,name,fn)
            hook.start()
            self.addCleanup(hook.stop)

    def test_all(self):
        cp.build('base')
        self.assertEqual(len(self.runs),6)
        cp.build('main')
        self.assertEqual(len(self.runs),84)
        self.assertEqual(set(self.probes),{'b_probe_101','restore_first'})
        self.assertEqual(len(self.probes['restore_first']),15)
        cp.build('wall')
        self.assertEqual(len(self.runs),126)
        self.assertFalse(any(n.startswith('wall_evo') for n in self.runs))
        cp.build('scale_lr')
        self.assertEqual(len(self.runs),138)
        cp.build('scale')
        self.assertEqual(len(self.runs),150)
        for n,c in self.runs.items():
            self.assertEqual(c["batch"]*c["model"].get("seq",256),8192)
            self.assertEqual(c["steps"],4096)
            self.assertEqual(c["save"],c["seed"]!=197)
            self.assertEqual(c.get("wall_s"),48 if n.startswith('wall_') else None)
        self.assertEqual(sum(c['save'] for c in self.runs.values()),138)
        locked=dict(expected(self.results['selection'],self.results['selection_large']))
        self.assertEqual(locked,{k:v for k,v in self.runs.items() if v['save']})

    def test_sparse_pair(self):
        self.best='c_slow'
        cp.build('wall')
        runs=list(self.runs)
        self.assertEqual(len(runs),48)
        for i,seed in enumerate(cp.SEEDS):
            control='extra_wall_c_fixed_'+str(seed)
            slow='wall_c_slow_'+str(seed)
            self.assertEqual(runs.index(control)-runs.index(slow),1 if i%2==0 else -1)
            self.assertFalse(self.runs[control]['save'])
            self.assertTrue(self.runs[slow]['save'])

    def test_reverse(self):
        for names in [cp.ALL,cp.BASE+('c_slow',)]:
            for i in [0,2,4]:
                self.assertEqual(cp.order(names,i),cp.order(names,i+1)[::-1])


if __name__=='__main__':
    unittest.main()
