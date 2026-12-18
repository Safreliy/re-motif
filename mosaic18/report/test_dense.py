"""A shared seed is not a shared FFN initialization. Check the actual transform."""
import unittest
import torch
from train import build_model


class DenseControl(unittest.TestCase):
    def test_private_ffn(self):
        dense,bank = [build_model(variant,d=16,heads=2,context=8).double()
                      for variant in ('narrow','width_bank:w512')]
        for name,p in dense.named_parameters():
            if not name.startswith('ffn.'):
                self.assertTrue(torch.equal(p,bank.get_parameter(name)))
        for layer,ffn in enumerate(dense.ffn):
            gu,down = bank.ffn.pack(layer)
            self.assertFalse(torch.equal(ffn.up.weight,gu))
            self.assertFalse(torch.equal(ffn.down.weight,down))
            with torch.no_grad():
                ffn.up.weight.copy_(gu)
                ffn.down.weight.copy_(down)
        x = torch.randn(2,3,16,dtype=torch.float64)
        for i in range(12):
            torch.testing.assert_close(dense.ffn(x,i),bank.ffn(x,i),atol=1e-12,rtol=1e-12)
        loss = sum(dense.ffn(x,i).sum()+bank.ffn(x,i).sum() for i in range(12))
        loss.backward()
        for i,ffn in enumerate(dense.ffn):
            s = slice(4*i,4*i+4)
            grad = torch.cat([w.grad[s].flatten(0,1) for w in (bank.ffn.G,bank.ffn.U)])
            torch.testing.assert_close(ffn.up.weight.grad,grad,atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(ffn.down.weight.grad,bank.ffn.D.grad[s].flatten(0,1).T,
                                       atol=1e-12,rtol=1e-12)
