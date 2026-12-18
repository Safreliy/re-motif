import unittest
import torch
from .dp import plan,encode,decode,pack,unpack
from .fit import initialize
from . import predict


class Precision(unittest.TestCase):
    def test_order(self):
        torch.manual_seed(1901)
        bits=[5,2,4,6,0,3,6]+[0]*249
        layout=plan(bits)
        self.assertEqual(layout['centers'],[3,6,0,2,5,1])
        w={key:torch.randn(7,128,128).bfloat16() for key in ('gate','up','down')}
        r=torch.randint(7,(16,2))
        x=torch.randn(16,128).bfloat16()
        y=torch.randn(16,2,128).bfloat16()
        b,c=initialize(w,(x,r,torch.rand(16,2),y),6,2,torch.tensor(layout['centers']))
        b['gain']=torch.ones(6,128)
        self.assertTrue(torch.equal(b['ids'][c,0],torch.arange(6)))
        state=encode(b,layout)
        z=decode(state)
        from .hybrid import expand
        torch.testing.assert_close(z,expand(state))
        for j,i in enumerate(layout['centers']):
            for key in w:
                self.assertTrue(torch.equal(z[key][j],unpack(*pack(w[key][i],bits[i]),bits[i])))
        self.assertTrue(torch.isfinite(predict(z,x,r)).all())
