import unittest
import torch
import numpy as np
from .fit import stats, optimize, metrics
from .core import dispatch,forward


class Fit(unittest.TestCase):
    def test_loss_and_counts(self):
        torch.manual_seed(1901)
        e,k,n,h,m = 13,8,79,17,11
        data = dict(x=torch.randn(n,h),ids=torch.rand(n,e).topk(4).indices,
                    p=torch.rand(n,4).softmax(1),y=torch.randn(n,4,h),
                    doc=['a']*40+['b']*39)
        bank = [torch.randn(k,*s) for s in ((m,h),(m,h),(h,m))]
        r,p = data['ids'],data['p']
        stat = stats(data,bank,e)
        for s in (1,2,4):
            initial = torch.rand(e,k).topk(s).indices
            rows = []
            for lam in (0.,1.):
                ids,a,history = optimize(stat,r,initial,lam)
                self.assertTrue(np.all(np.diff([x['objective'] for x in history])<=1e-8))
                row, = metrics(data,bank,[(ids,a)])
                rows.append(row)
                self.assertAlmostEqual(row['calls'],history[-1]['calls'])
                plan = dispatch(r,p,ids,a,k,'union')
                pred = forward(data['x'],bank,plan)
                target = (data['y']*p[...,None]).sum(1)
                self.assertAlmostEqual(row['moe'],float((pred-target).norm()/target.norm()),places=5)
                per = forward(data['x'].repeat_interleave(4,0),bank,
                              dispatch(r.reshape(-1,1),torch.ones(n*4,1),ids,a,k,'naive'))
                err = ((per.reshape(n,4,h)-data['y'])*p[...,None]).square().sum()
                base = (data['y']*p[...,None]).square().sum()
                ridge = ((1e-4*stat[0].trace(axis1=1,axis2=2)/k+stat[2].sum()/r.numel()*1e-9)
                         *a.square().sum(1).numpy()).sum()
                value = (float(err)+ridge)/float(base)+lam*row['calls']/4
                self.assertAlmostEqual(value,history[-1]['objective'],places=5)
            self.assertLess(rows[1]['calls'],rows[0]['calls'])
