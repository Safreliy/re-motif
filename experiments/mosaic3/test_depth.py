"""Small scalar reference for the separate L3 development probe."""
import math
import unittest
import torch

if __package__:
    from .depth import Deep
else:
    from depth import Deep


def reference(net, x, task):
    lib = net.library()
    idx = net.addr_logits[task].argmax(-1).tolist()
    routes = net.route_logits[task].argmax(-1).tolist()
    bank = lib["bank"].tolist()
    for l in range(net.L):
        d = (1,2,4,8)[l%4]
        y = [0.]*net.W
        for i,r in enumerate(routes[l]):
            s = (d,2 if d == 1 else 1,net.W//4+1,net.W//2+1)[r]
            z = [x[i],x[(i+s)%net.W]]
            ids = idx[l][i]
            if net.level == 3:
                ids = lib["pairs"][ids].tolist()
            for j,slot in enumerate(ids):
                rows = lib["defs"][slot].tolist() if net.level >= 2 else slot
                width = 2
                if net.mixed:
                    width = 1+int(lib["width"][slot] if net.level >= 2 else
                                  net.width_logits[task,l,i,j].argmax())
                h = [math.tanh(sum(a*b for a,b in zip(bank[k],z))) for k in rows[0][:width]]
                z = [sum(a*b for a,b in zip(bank[k],h)) for k in rows[1]]
                if j == 0:
                    z = [math.tanh(v) for v in z]
            y[i] += z[0]
            y[(i+d)%net.W] += z[1]
        x = [math.tanh(v/math.sqrt(2)) for v in y]
    return [b+sum(a*h[c] for a,h in zip(x,net.head[task].tolist()))
            for c,b in enumerate(net.bias[task].tolist())]


class TestDeep(unittest.TestCase):
    def test_all(self):
        torch.set_num_threads(1)
        torch.manual_seed(39271)
        x = torch.randn(2,4,32,dtype=torch.float64)
        for level in (1,2,3):
            for mixed in (False,True):
                lib = None
                for transfer in (False,True):
                    net = Deep(level,mixed,42,[3,5],lib,W=32,L=4,K=7,M=13,D=17).double()
                    y = net(x)
                    hard = net(x,mode="hard")
                    torch.testing.assert_close(y,hard,atol=1e-13,rtol=1e-13)
                    for t in range(2):
                        expected = [reference(net,u,t) for u in x[t].tolist()]
                        torch.testing.assert_close(y[t],torch.tensor(expected,dtype=y.dtype),
                                                   atol=1e-13,rtol=1e-13)
                    (y.square().mean()+net.penalty()).backward()
                    for k,p in net.named_parameters():
                        self.assertGreater(p.grad.norm().item(),0.,k)
                    if transfer:
                        self.assertTrue(torch.equal(initial,hard))
                        self.assertFalse(net.bank.requires_grad)
                    initial, lib = hard,net.library()


if __name__ == "__main__":
    unittest.main()
