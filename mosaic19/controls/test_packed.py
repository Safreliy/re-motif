import unittest
import torch
from . import predict,quant
from .packed_dp import pack,unpack,STEPS
from .packed import DPExperts


class PackedSmoke(unittest.TestCase):
    def test_packed(self):
        torch.manual_seed(1901)
        gu = torch.randn(20,256,128).bfloat16()
        d = torch.randn(20,128,128).bfloat16()
        gu[2,0] = 0
        bits = [0,2,3,4,5,6,0,5,6,2]+[3]*10
        model = DPExperts(zip(gu.split(8),d.split(8)),bits)
        self.assertEqual(sum(t.nbytes for t in model.buffers()),
            sum(1+3*128*128*(q*8+1)//64 for q in bits if q))
        for i,q in enumerate(bits):
            for w in (gu[i],d[i]):
                if q:
                    z = unpack(*pack(w,q),q)
                    w.copy_(quant(w,q,128,STEPS[q]))
                    self.assertTrue(torch.equal(z,w))
                else:
                    w.zero_()
        for n in [1,31]:
            x = torch.randn(n,128).bfloat16()
            p,ids = torch.rand(n,len(gu)).topk(8)
            out = predict((*gu.chunk(2,1),d),x,ids)
            ref = sum((out*p.bfloat16().unsqueeze(-1)).gather(
                1,ids.argsort(1).unsqueeze(-1).expand_as(out)).unbind(1))
            torch.testing.assert_close(model(x,ids,p),ref)
