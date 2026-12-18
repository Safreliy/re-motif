"""Run from mosaic17 with python -m unittest bank.test_bank."""
import unittest
import torch
from torch.nn import functional as F
from bank import build


class PhysicalBank(unittest.TestCase):
    def test_maps(self):
        for name in ("whole","matrix","independent128"):
            bank = build(name,d=8)
            stats = bank.stats()
            self.assertEqual(stats["unique"],3*6144*8)
            self.assertEqual(stats["expanded_bank"],2*stats["unique"])
            for row in stats["refs"].values():
                self.assertEqual(set(row),{2})
            triples = bank.maps.flatten(0,1)
            self.assertEqual(len(triples.unique(dim=0)),len(triples)//(2 if name=="whole" else 1))
            if name == "matrix":
                self.assertEqual(stats["maps"][6:],[[[i,(i+1)%6,(i+2)%6]] for i in range(6)])

    def test_explicit_calls(self):
        for name in ("matrix_gate","whole_gate","cstatic"):
            bank = build(name,d=8,hidden=96).double()
            x = torch.randn(2,3,8,dtype=torch.double,requires_grad=True)
            def explicit(i):
                y = sum((F.silu(x @ bank.G[g].T)*(x @ bank.U[u].T)) @ bank.D[d]
                        for g,u,d in bank.maps[i])
                return y * (2*torch.sigmoid(-(x @ bank.gate.weight[i:i+1].T).float()))
            actual = torch.stack([bank(x,i) for i in range(12)])
            reference = torch.stack([explicit(i) for i in range(12)])
            torch.testing.assert_close(actual,reference)
            params = [x,*bank.parameters()]
            a,b = [torch.autograd.grad(y.square().sum(),params) for y in (actual,reference)]
            torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
            optimizer = torch.optim.AdamW(bank.parameters())
            actual = sum(bank(x,i).sum() for i in range(12))
            actual.backward()
            optimizer.step()
            self.assertEqual(len(optimizer.state),4)
            for w in bank.parameters():
                self.assertEqual(optimizer.state[w]["exp_avg"].shape,w.shape)

    def test_narrow(self):
        from train import build_model
        baseline,gated = [build_model(v,170701,d=32,heads=4,hidden=96)
                          for v in ("narrow","bank:narrow_gate")]
        gated.ffn.gate.weight.data.zero_()
        x = torch.randint(4096,(2,5))
        torch.testing.assert_close(baseline(x),gated(x),atol=0,rtol=0)
