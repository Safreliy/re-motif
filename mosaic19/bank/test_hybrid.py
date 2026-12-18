import unittest
import torch
from . import predict
from .hybrid import calibrate, encode, expand


class Hybrid(unittest.TestCase):
    def test_gain(self):
        torch.manual_seed(1901)
        b={n:(.03*torch.randn(3,128,128)).bfloat16() for n in ('gate','up','down')}
        b.update(gain=torch.ones(3,128),ids=torch.tensor([[0,1],[1,2],[2,1],[0,2]]),
                 coef=torch.tensor([[1.,0],[1.,0],[1.,0],[.2,.1]]))
        x=torch.randn(32,128).bfloat16()
        r=torch.randint(4,(32,2))
        y=predict(b,x,r).bfloat16()
        try:
            z=expand(encode(b,1))
        except ModuleNotFoundError as error:
            if error.name!='mosaic19.inference':
                raise
            self.skipTest('requires inference.packed')
        self.assertEqual(z['gate'].shape,b['gate'].shape)
        snapshots={1:None,12:None}
        sample=x,r,torch.rand(32,2),y
        got,_=calibrate(z,sample,12,16,1901,snapshots=snapshots,reference=(r,y))
        replay,_=calibrate(z,sample,12,16,1901)
        torch.testing.assert_close(replay,snapshots[12])
        self.assertFalse(torch.equal(snapshots[1]['coef'],got['coef']))
        self.assertGreater(float((got['gain']-1).abs().sum()),0.)
        self.assertGreater(float((got['coef']-z['coef']).abs().sum()),0.)
        self.assertTrue(torch.isfinite(predict(got,x,r)).all())
        from .hybrid import diagonal
        keep=diagonal(b,torch.arange(3),False)['coef'].bool()
        diag,_=calibrate(z,(x,r,torch.rand(32,2),y),8,16,1901,keep=keep)
        self.assertEqual(int(diag['coef'].count_nonzero()),3)
        self.assertEqual(float(predict(diag,x,torch.full_like(r,3)).abs().sum()),0.)

    def test_diagonal(self):
        from .hybrid import diagonal
        b=dict(ids=torch.tensor([[0,1],[0,1],[1,0]]),
               coef=torch.tensor([[.2,.3],[1.1,.2],[.8,.7]]),gain=torch.full((2,8),.9))
        c=torch.tensor([1,2])
        diag=diagonal(b,c)
        torch.testing.assert_close(diag['coef'],torch.tensor([[0.,0.],[1.1,0.],[.8,0.]]))
        raw=diagonal(b,c,False)
        torch.testing.assert_close(raw['gain'],torch.ones_like(b['gain']))
        torch.testing.assert_close(raw['coef'],torch.tensor([[0.,0.],[1.,0.],[1.,0.]]))
