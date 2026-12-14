"""CPU checks. Run from repository root with python -m unittest experiments.mosaic3.test_model."""
import json
import math
import unittest

import torch

if __package__:
    from .model import Mosaic
else:
    from model import Mosaic


def scalar(net, x):
    # Pure Python reference operates only on the serialized model.
    w = net["W"]
    for l in range(net["L"]):
        stride = (1, 2, 4, 8)[l % 4]
        offsets = [stride, 2 if stride == 1 else 1, w//4+1, w//2+1]
        y = [0.] * w
        for i, r in enumerate(net["routes"][l]):
            pair = (x[i], x[(i + offsets[r]) % w])
            if net["free"]:
                weights = net["weights"][l][i]
            else:
                ids = net["indices"][l][i]
                if net["hier"]:
                    ids = net["defs"][ids]
                weights = [[net["bank"][k] for k in row] for row in ids]
            z = [math.tanh(a*pair[0] + b*pair[1]) for a, b in weights[0]]
            for j, (a, b) in enumerate(weights[1]):
                y[(i + stride*j) % w] += a*z[0] + b*z[1]
        x = [math.tanh(v / math.sqrt(2)) for v in y]
    return [bias + sum(v*row[c] for v, row in zip(x, net["head"]))
            for c, bias in enumerate(net["bias"])]


def relaxed_reference(net, x, params, tau, mode):
    # Differentiate an independent gather/reduce reference. For STE, anchor hard
    # probabilities at the unperturbed base point throughout the finite difference.
    def choice(key):
        prob = (params[key]/tau).softmax(-1)
        if mode == "soft":
            return prob
        base = getattr(net, key)
        unit = torch.nn.functional.one_hot(base.argmax(-1), base.size(-1))
        return unit + (prob - (base/tau).softmax(-1))

    weights = params["bank"]
    if net.hier:
        weights = torch.einsum("mabk,ki->mabi", choice("def_logits"), weights)
        weights = torch.einsum("tlwm,mabi->tlwabi", choice("addr_logits"), weights)
    else:
        weights = torch.einsum("tlwabk,ki->tlwabi", choice("addr_logits"), weights)
    routes = choice("route_logits")
    for l in range(net.L):
        d = 1 << (l % 4)
        candidates = (d, 1 if d != 1 else 2, net.W//4+1, net.W//2+1)
        other = sum(torch.roll(x, -s, -1)*routes[:, l, None, :, j]
                    for j, s in enumerate(candidates))
        u = torch.stack([x, other], -1)
        z = torch.einsum("tnwi,twoi->tnwo", u, weights[:, l, :, 0]).tanh()
        v = torch.einsum("tnwi,twoi->tnwo", z, weights[:, l, :, 1])
        x = ((v[..., 0] + torch.roll(v[..., 1], d, -1))/math.sqrt(2)).tanh()
    return x @ params["head"] + params["bias"][:, None]


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(391)

    def test_routes(self):
        with self.assertRaises(ValueError):
            Mosaic(W=28)
        for width in range(16, 257, 4):
            if width == 28:
                continue
            net = Mosaic(W=width, L=4, route="learned")
            self.assertTrue((net.sources.sort(-1).values.diff() > 0).all())
            self.assertTrue(torch.equal(net.sources[..., 0], torch.arange(width).expand(4, -1)))
            self.assertTrue(torch.equal(net.targets[..., 1].sort().values,
                                        torch.arange(width).expand(4, -1)))
            random = Mosaic(W=width, L=4, route="random")
            self.assertTrue(torch.equal(net.initial_routes, random.initial_routes))

    def test_audit(self):
        if __package__:
            from .graph import diagnostics, ablations
        else:
            from graph import diagnostics, ablations
        net = Mosaic(W=16, L=3, T=3, route="learned", hier=True)
        x = torch.randn(3, 30, 16)
        y = net(x).argmax(-1)
        original = {k:v.clone() for k,v in net.state_dict().items()}
        scores = ablations(net, x, y, swap=[0, 1, 2])
        self.assertEqual(scores, ablations(net, x, y, swap=[0, 1, 2]))
        for s in scores:
            self.assertEqual(s["initial_pp"], 0.)
            self.assertEqual(s["exchange_pp"], 0.)
            self.assertGreaterEqual(s["top_count"], 2)
        for k,v in net.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))
        stats = diagnostics(net)
        for s in stats:
            self.assertEqual((s["live_inputs"], s["live_outputs"], s["live_classes"],
                              s["live_placements"]), (16, 16, 5, 48))
        with torch.no_grad():
            net.head[0].zero_()
        s = diagnostics(net)[0]
        self.assertEqual((s["live_inputs"], s["live_classes"], s["live_placements"],
                          s["macro"]["types"]), (0, 0, 0, 0))

    def test_exact(self):
        x = torch.randn(2, 3, 16, dtype=torch.double)
        for route in ("fixed", "random", "learned"):
            for hier, free in ((False, False), (True, False), (False, True)):
                for head in (False, True):
                    net = Mosaic(W=16, L=5, K=7, M=11, T=2, C=3, hier=hier,
                                 route=route, head=head, free=free).double()
                    static = net.compile_hard()
                    y = net(x, selection="hard")
                    self.assertEqual(len(list(static.parameters())), 0)
                    self.assertTrue(torch.equal(static(x), y))
                    torch.testing.assert_close(net(x), y, atol=1e-14, rtol=1e-14)
                    for task in range(2):
                        obj = json.loads(json.dumps(net.export(task)))
                        z = [scalar(obj, v) for v in x[task].tolist()]
                        torch.testing.assert_close(torch.tensor(z, dtype=y.dtype), y[task],
                                                   atol=1e-13, rtol=1e-13)
                    if not free:
                        clone = Mosaic(W=16, L=5, K=7, M=11, T=2, C=3, hier=hier,
                                       route=route, head=head, library=net.library()).double()
                        self.assertTrue(torch.equal(clone(x), y))
                        self.assertFalse(clone.bank.requires_grad)
                        self.assertFalse(hasattr(clone, "def_logits"))
                        self.assertEqual(set(dict(clone.named_parameters())),
                                         {"addr_logits"} | ({"head", "bias"} if head else set())
                                         | ({"route_logits"} if route == "learned" else set()))

    def test_gradients(self):
        x = torch.randn(2, 3, 16, dtype=torch.double)
        target = torch.randn(2, 3, 3, dtype=torch.double)
        tau, eps = .43, 1.e-5
        for hier in (False, True):
            for mode in ("soft", "ste"):
                net = Mosaic(W=16, L=4, K=5, M=7, T=2, C=3, hier=hier, route="learned").double()
                params = dict(net.named_parameters())
                y = net(x, tau, mode)
                (y * target).sum().backward()
                with torch.no_grad():
                    ref = relaxed_reference(net, x, params, tau, mode)
                    torch.testing.assert_close(y, ref, atol=1e-13, rtol=1e-13)
                    for key, tensor in params.items():
                        self.assertGreater(tensor.grad.norm().item(), 1.e-12)
                        delta = torch.randn_like(tensor)
                        delta /= delta.norm()
                        grad = (tensor.grad * delta).sum()
                        f = lambda sign: relaxed_reference(
                            net, x, dict(params, **{key: tensor + sign*eps*delta}), tau, mode)
                        fd = ((f(1) - f(-1)) * target).sum() / (2*eps)
                        torch.testing.assert_close(grad, fd, atol=2.e-9, rtol=1.e-6,
                                                   msg=f"{hier=} {mode=} {key=} {grad=} {fd=}")

    def test_frozen_transfer(self):
        x = torch.randn(2, 4, 16)
        net = Mosaic(W=16, L=3, K=8, M=8, T=2, hier=True, route="learned")
        lib = net.library()
        net = Mosaic(W=16, L=3, K=8, M=8, T=2, hier=True, route="learned",
                     head=False, map_seed=[1001, 1002], library=lib)
        static = net.compile_hard()
        y = static(x)
        opt = torch.optim.Adam(net.parameters(), lr=.1)
        for _ in range(5):
            opt.zero_grad()
            net(x).mean().backward()
            opt.step()
        self.assertFalse(torch.equal(net(x), y))
        self.assertTrue(torch.equal(static(x), y))
        self.assertTrue(torch.equal(net.bank, lib["bank"]))
        self.assertTrue(torch.equal(net.defs, lib["defs"]))


if __name__ == "__main__":
    unittest.main()
