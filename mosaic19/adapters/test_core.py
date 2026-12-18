import unittest

import torch
from torch.nn.functional import silu

from .pilot import Adapter, cache, run


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.bank = dict(gate=torch.randn(4,6,8),up=torch.randn(4,6,8),down=torch.randn(4,8,6),
                         ids=torch.tensor([[0,1],[2,0],[0,3]]),coef=torch.randn(3,2))
        self.x = torch.randn(10,8)
        self.route = torch.randint(3,(10,2))
        self.y,self.h = cache(self.bank,self.x,self.route)

    def test_lora(self):
        b = self.bank
        model = Adapter(b,'lora',60)
        model.b.data.normal_()
        pred = model(self.x,self.route,self.y,self.h)
        for i,x in enumerate(self.x):
            for j,e in enumerate(self.route[i]):
                ref = 0
                for k,c in zip(b['ids'][e],b['coef'][e]):
                    h = silu(b['gate'][k]@x)*(b['up'][k]@x)
                    ref += c*((b['down'][k]+model.b.T@model.a.T)@h)
                torch.testing.assert_close(pred[i,j],ref,atol=1e-4,rtol=1e-5)

    def test_pilot(self):
        before = {k:v.clone() for k,v in self.bank.items()}
        raw = [(self.x,self.route,torch.randn(10,2,8),torch.rand(10,2),['a','b']*5)]*2
        rows = list(run(self.bank,raw,1901,4,[2400],40))
        self.assertEqual(len(rows),9)
        self.assertEqual(rows[4]['trainable'],rows[5]['trainable'])
        for k,v in self.bank.items():
            torch.testing.assert_close(v,before[k])



    def test_refine(self):
        from .refine import forward
        b = self.bank
        for k in ('gate','up','down','coef'):
            b[k].requires_grad_()
        pred = forward(b,self.x,self.route)
        ref = (self.y*b['coef'][self.route][...,None]).sum(2)
        torch.testing.assert_close(pred,ref)
        pred.square().sum().backward()
        for k in ('gate','up','down','coef'):
            self.assertGreater(b[k].grad.norm(),0)
