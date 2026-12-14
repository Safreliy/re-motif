"""Small mechanism checks, no CIFAR data."""
import sys
from pathlib import Path
import unittest

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from episodes import calibrate,digest,frozen,new_map,objective,optimizer,rms,update


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        root = new_map(999,0,0)
        self.shared = root.bank,root.def_logits
        self.maps = [new_map(999,0,s,self.shared) for s in range(2)]
        g = torch.Generator().manual_seed(1200)
        self.batches = [(torch.randn(8,5,64,generator=g),torch.randint(5,(8,5),generator=g))
                        for _ in range(2)]

    def test_swap(self):
        a,b = self.maps
        initial = digest(*self.shared)
        opts = list(map(optimizer,self.maps))
        calibrate(self.maps,opts,self.batches)
        self.assertEqual(digest(*self.shared),initial)
        self.assertIs(a.def_logits,b.def_logits)
        self.assertIs(a.bank,b.bank)
        self.assertIsNot(a.addr_logits,b.addr_logits)
        self.assertTrue(all(p.grad is None for p in self.shared))
        params = [p for net in self.maps for p in
                  (net.addr_logits,net.route_logits,net.head,net.bias)]
        before = digest(*params)
        # Independent crossed loss with map parameters treated as constants.
        for p in params:
            p.requires_grad_(False)
        for p in self.shared:
            p.requires_grad_(True)
        target = sum(objective(net,self.batches[1-i],1.,True)[0]
                     for i,net in enumerate(self.maps))/2
        grad = torch.autograd.grad(target,self.shared)
        opt = torch.optim.SGD(self.shared,lr=.01)
        update(self.maps,opt,self.batches,0,True)
        for p,g in zip(self.shared,grad):
            torch.testing.assert_close(p.grad,g)
            self.assertGreater(p.grad.norm().item(),0.)
        self.assertNotEqual(initial,digest(*self.shared))
        self.assertEqual(before,digest(*params))
        self.assertTrue(all(p.grad is None for p in params))

    def test_rms(self):
        lib = self.maps[0].library()
        record = dict(seed=999,method="reset_query",bank=(lib["bank"]*1.3).tolist(),
                      defs=lib["defs"].roll(1,0).tolist())
        scaled = frozen(record,"rms")
        self.assertTrue(torch.equal(scaled["defs"],lib["defs"]))
        torch.testing.assert_close(rms(scaled["bank"]),rms(torch.tensor(record["bank"])))


if __name__ == "__main__":
    unittest.main()
