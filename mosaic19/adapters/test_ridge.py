import unittest
import torch
from .ridge import moments,nmse,fit,cache


class RidgeTest(unittest.TestCase):
    def test_normal(self):
        torch.manual_seed(15)
        b = dict(gate=torch.randn(4,6,8),up=torch.randn(4,6,8),down=torch.randn(4,8,6),
                 ids=torch.randint(4,(16,2)),coef=torch.randn(16,2))
        z = dict(x=torch.randn(30,8),ids=torch.randint(16,(30,4)),p=torch.rand(30,4),
                 y=torch.randn(30,4,8),doc=['1','2']*15)
        g,_ = moments(b,z,'cpu')
        c = b['coef'].flatten().double()
        f = fit(g,c,.01)
        self.assertLess(nmse(g,f),nmse(g,c))
        y,_ = cache(b,z['x'],z['ids'])
        target = (z['p'][...,None]*z['y']).sum(1)
        for a in (c,f):
            pred = (y*a.view(16,2)[z['ids']][...,None]).sum(2)
            err = ((pred*z['p'][...,None]).sum(1)-target).square().sum()/target.square().sum()
            self.assertAlmostEqual(nmse(g,a)/float(err),1.,places=5)
