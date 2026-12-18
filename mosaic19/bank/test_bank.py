"""Synthetic arithmetic checks only."""
import unittest
import torch
from torch.nn.functional import silu, linear
from . import predict
from .fit import fit, initialize, evaluate


class Arithmetic(unittest.TestCase):
    def test_grad(self):
        torch.manual_seed(19)
        b = {n:torch.randn(*s,requires_grad=True) for n,s in
             dict(gate=(4,6,5),up=(4,6,5),down=(4,5,6),coef=(6,2),left=(6,2,5),right=(6,5,2)).items()}
        b['ids']=torch.tensor([[0,1],[1,2],[2,0],[0,1],[2,1],[3,0]])
        x=torch.randn(7,5,requires_grad=True)
        r=torch.randint(5,(7,3))
        def one(a,e):
            z=linear(linear(a,b['left'][e]),b['right'][e])
            for c,j in zip(b['coef'][e],b['ids'][e]):
                z=z+c*linear(silu(linear(a,b['gate'][j]))*linear(a,b['up'][j]),b['down'][j])
            return z
        ref=torch.stack([torch.stack([one(a,e) for e in row]) for a,row in zip(x,r)])
        pred=predict(b,x,r)
        torch.testing.assert_close(pred,ref,atol=1e-5,rtol=1e-5)
        params=[x]+[v for v in b.values() if v.requires_grad]
        torch.testing.assert_close(torch.autograd.grad(ref.sum(),params),
                                   torch.autograd.grad(pred.sum(),params),atol=2e-5,rtol=1e-5)

    def test_fit(self):
        torch.manual_seed(19)
        w=dict(gate=torch.randn(6,6,5),up=torch.randn(6,6,5),down=torch.randn(6,5,6))
        x=torch.randn(40,5)
        r=torch.randint(6,(40,2))
        y=predict(dict(w,ids=torch.arange(6)[:,None],coef=torch.ones(6,1)),x,r)
        sample=x,r,torch.rand(40,2),y
        docs=torch.arange(40)//10
        b,_=initialize(w,sample,6,2)
        self.assertLess(evaluate(b,sample,docs)['expert_nmse'],1e-10)
        b,_=initialize(w,sample,3,2)
        z,history=fit(b,sample,16,12,2,19,.001)
        self.assertGreater((z['gate']-b['gate']).abs().max(),0)
        self.assertGreater(z['right'].abs().max(),0)
        self.assertEqual(len(evaluate(z,sample,docs)['docs']),4)

    def test_checkpoint(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from . import Bank
        torch.manual_seed(1901)
        b=dict(gate=torch.randn(3,8,6),up=torch.randn(3,8,6),down=torch.randn(3,6,8),
               ids=torch.randint(3,(4,2)),coef=torch.randn(4,2))
        x=torch.randn(2,129,6)
        ids=torch.randint(4,(258,2))
        p=torch.rand(258,2)
        with TemporaryDirectory(dir='.') as d:
            path=Path(d)/'check.pt'
            torch.save(b,path)
            got=Bank(path,device='cpu')(x,ids,p)
        ref=(predict(b,x.flatten(0,1),ids)*p[:,:,None]).sum(1).reshape_as(x)
        torch.testing.assert_close(got,ref,atol=1e-5,rtol=1e-5)

    def test_paired(self):
        from .analyze import paired, FP8
        self.assertEqual(FP8*40,32220119040)
        before={'0':[1,2,4,8], '1':[1,2,8,16]}
        after={'0':[1,2,2,8], '1':[1,2,4,16]}
        self.assertEqual(paired(before,after,draws=100),[-.25,-.25])

    def test_pruning(self):
        from .run import pruned_teacher
        eye=dict(gate=torch.randn(4,8,6),up=torch.randn(4,8,6),down=torch.randn(4,6,8),
                 ids=torch.arange(4)[:,None],coef=torch.ones(4,1))
        x=torch.randn(2,6)
        ids=torch.tensor([[1,0],[3,2]])
        teacher=predict(eye,x,ids)
        pruned=pruned_teacher(eye,torch.tensor([3,0]))
        torch.testing.assert_close(predict(pruned,x,ids),
                                   teacher*torch.tensor([[0,1],[1,0]])[:,:,None])
        self.assertEqual(eye['coef'].sum(),4)

    def test_resume(self):
        import argparse
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from .all_layers import verify,spec,digest
        self.assertEqual(len(spec('0:40')),40)
        with self.assertRaises(ValueError):
            spec('-1:2')
        with TemporaryDirectory(dir='.') as d:
            args=argparse.Namespace(data=d,tag='_all',k=192,q4=80)
            out=Path(d)/'test.pt'
            out.write_bytes(b'header')
            params=dict(vars(args),layer=3,s=2,seed=1901,steps=128,lr=.003,rank=0,batch=128,limit=32768)
            log=dict(path=out.as_posix(),inputs={},payload=dict(coef=2048),sha256=digest(out),args=params)
            for split in ('train','calibration','dev'):
                path=Path(d)/f'L03_{split}.pt'
                path.write_bytes(split.encode())
                log['inputs'][split]=dict(sha256=digest(path))
            verify(log,args,3,out)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                verify(log,args,3,out)

    def test_omitted(self):
        from .omitted import energies
        y=torch.tensor([[[2.,0],[-2.,1.]],[[3.,2.],[1.,4.]]])
        mask=torch.tensor([[True,False],[False,False]])
        v=energies(y,torch.full((2,2),.5),mask)
        self.assertEqual(v['excluded_energy'],1)
        self.assertEqual(v['projection'],0)
        self.assertEqual(v['affected'],1)
        self.assertEqual(v['energy'],v['retained_energy']+2*v['projection']-v['excluded_energy'])
