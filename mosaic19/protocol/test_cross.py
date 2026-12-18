"""Small CPU smoke on the merged B/C code, including cancellation and residual."""
import unittest
import torch
from .audit_bank import replay


class Cross(unittest.TestCase):
    def test_cross(self):
        from mosaic19.bank import predict
        from mosaic19.composition.core import dispatch, forward
        torch.manual_seed(1901)
        x = torch.randn(13,16).bfloat16()
        p = torch.rand(13,8).softmax(1)
        ids = torch.rand(13,12).topk(8).indices
        for s in (1,2,4):
            b = dict(gate=torch.randn(5,8,16).bfloat16(),up=torch.randn(5,8,16).bfloat16(),
                     down=torch.randn(5,16,8).bfloat16(),ids=torch.randint(5,(12,s)),
                     coef=torch.randn(12,s))
            if s>1:
                b['ids'][0,:2] = 1
                b['coef'][0,:2] = torch.tensor([1.,-1.])
            y = predict(b,x,ids)
            a = dict(x=x,ids=ids,p=p,y=y)
            stats = replay(b,a)
            self.assertLess(stats['expert_nmse'],1e-5)
            self.assertLess(stats['union_rel'],1e-5)
            z = (y*p[:,:,None]).sum(1)
            plan = dispatch(ids,p,b['ids'],b['coef'],5,'union')
            self.assertAlmostEqual(stats['mean_unique'],len(plan[0])/len(x),places=5)
            out = forward(x,[b[k] for k in ('gate','up','down')],plan)
            self.assertLess(float((z-out).norm()/z.norm()),1e-5)
            b.update(left=torch.randn(12,3,16).bfloat16(),right=torch.randn(12,16,3).bfloat16())
            a['y'] = predict(b,x,ids)
            self.assertLess(replay(b,a)['moe_nmse'],1e-5)

    def test_hybrid_decode(self):
        from mosaic19.bank.hybrid import encode,expand
        from mosaic19.protocol.audit_bank import component
        torch.manual_seed(1919)
        b = dict(gate=torch.randn(7,128,256).bfloat16(),up=torch.randn(7,128,256).bfloat16(),
                 down=torch.randn(7,256,128).bfloat16(),ids=torch.randint(7,(12,2)),
                 coef=torch.randn(12,2),gain=torch.rand(7,128))
        x = torch.randn(16,256).bfloat16()
        ids = torch.rand(16,12).topk(8).indices
        from mosaic19.bank import predict
        for count in (0,3):
            state = encode(b,count)
            ref = expand(state)
            for key in ('gate','up','down'):
                for i in range(7):
                    self.assertTrue(torch.equal(component(state,key,i),ref[key][i].float()))
            y = predict(ref,x,ids)
            a = dict(x=x,ids=ids,p=torch.rand(16,8).softmax(1),y=y)
            self.assertLess(replay(state,a)['moe_nmse'],1e-5)
