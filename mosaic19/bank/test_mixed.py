"""Smoke tests only, no data from the real teacher."""
import unittest
import torch
from .mixed_pilot import decision, fit_pair, LAYERS
from .fit import initialize


class Mixed(unittest.TestCase):
    def test_pair(self):
        torch.manual_seed(1901)
        w={k:torch.randn(6,8,8) for k in ('gate','up','down')}
        train=(torch.randn(16,8),torch.randint(6,(16,2)),torch.rand(16,2),torch.randn(16,2,8))
        b,c=initialize(w,train,4,2,torch.tensor([2,0,1,5]))
        b['gain']=torch.ones(4,8)
        original={k:v.clone() for k,v in b.items()}
        m,s=fit_pair(b,c,train,{'technical':train,'books':train},dict(steps=3,batch=8,seed=1901))
        torch.testing.assert_close(original,b)
        for k in ('gate','up','down','ids'):
            torch.testing.assert_close(m[k],b[k])
        for key in ('diagonal','shared'):
            self.assertEqual(s[key]['technical'],s[key]['books'])
            self.assertEqual(len(s[key]['history']),3)
        self.assertFalse(torch.equal(m['coef'],b['coef']))

    def test_rule(self):
        rows=[dict(layer=i,bytes=267800000,scores={k:{d:dict(moe_nmse=v) for d in ('technical','books')}
              for k,v in [('raw',1.),('shared',.8),('diagonal',.9)]}) for i in LAYERS]
        self.assertTrue(decision(rows)['propose'])
        rows[0]['bytes']=270000000
        self.assertFalse(decision(rows)['propose'])
        rows[0]['bytes']=267800000
        rows[0]['scores']['shared']['books']['moe_nmse']=2
        self.assertFalse(decision(rows)['propose'])
