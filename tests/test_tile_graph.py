"""Run with python -m unittest discover -s tests -p test_tile_graph.py -v."""
import json
import unittest
from dataclasses import replace

import torch

from tile_graph import TileGraph, validate


class TestTiles(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(764)

    def test_example(self):
        net = TileGraph.example(5).double()
        self.assertEqual(net.inputs, [[-1]*2]*3 + [[0, 0, 1, 1], [2, 2]])
        self.assertEqual(net.outputs, [3]*4 + [4]*2)
        clone = net.untied()
        x = torch.randn(7, 6, 5, dtype=torch.double, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        calls = []
        hook = net.tiles["A"].register_forward_hook(
            lambda m, args, y: calls.append((tuple(map(id, m.parameters())), y)))
        y, trace = net(x, return_trace=True)
        hook.remove()
        other = clone(x2)
        torch.testing.assert_close(y, other, atol=0, rtol=0)
        ids = [0, 1, 2, 4]
        self.assertEqual(len(calls), 4)
        self.assertEqual(len({p for p, _ in calls}), 1)
        self.assertEqual(len({t.data_ptr() for _, t in calls}), 4)
        for i, (_, t) in zip(ids, calls):
            self.assertIs(t, trace[i])
        torch.testing.assert_close(trace[3], net.tiles["B"](torch.cat(trace[:2], 1)))
        torch.testing.assert_close(trace[4], net.tiles["A"](trace[2]))
        target = torch.randn_like(y)
        (y-target).square().mean().backward()
        (other-target).square().mean().backward()
        torch.testing.assert_close(x.grad, x2.grad)
        copies = [clone.tiles[clone.placements[i].type] for i in ids]
        contributions = []
        errors = []
        for name, param in net.tiles["A"].named_parameters():
            parts = [m.get_parameter(name) for m in copies]
            self.assertEqual(len({p.data_ptr() for p in [param] + parts}), 5)
            self.assertTrue(all(p.grad.norm() > 0 for p in parts))
            contributions.append([p.grad.norm().item() for p in parts])
            total = sum(p.grad for p in parts)
            errors.append((param.grad-total).abs().max().item())
            torch.testing.assert_close(param.grad, total, rtol=1e-12, atol=1e-14)
        print(json.dumps(dict(ids=ids, A_gradient_norms=contributions, max_error=max(errors))))

    def test_reject(self):
        places = list(TileGraph.example(4).placements)
        for message, invalid in [
            ("overlap", places+[places[0]]),
            ("unreachable output", places[:-1]),
            ("unreachable or out-of-order", places[1:]),
            ("unreachable or out-of-order", places[::-1]),
            ("out of bounds", places[:-1]+[replace(places[-1], lane=5)]),
            ("inconsistent shape", places[:3]+[replace(places[3], type="A")]),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                validate(4, 6, invalid)
        with self.assertRaises(ValueError):
            TileGraph(8, 12, 3, copies=5)

    def test_training_fields(self):
        for d, w, c in [(4,12,1),(8,12,1),(8,12,2),(8,12,4),
                        (16,12,2),(8,24,2),(16,24,2)]:
            net = TileGraph(d,w,4,c)
            uniform = TileGraph(d,w,4,c,homogeneous=True)
            info = json.loads(json.dumps(net.describe()))
            self.assertEqual(info["parameters"], c*(74*16+22*4))
            self.assertEqual(info["parameters"], uniform.describe()["parameters"])
            self.assertEqual(info["macs"], uniform.macs)
            self.assertEqual(info["macs"], 156*16*(d*w//48))
            self.assertEqual(len(info["types"]), 4*c)
            self.assertEqual(len(info["placements"]), 9*d*w//48)
            independent = net.untied()
            self.assertEqual(independent.macs, net.macs)
            self.assertEqual(len(independent.tiles), len(net.placements))
            x = torch.randn(5,w,4,requires_grad=True)
            y, trace = net(x, return_trace=True)
            torch.testing.assert_close(y, independent(x))
            # Independent execution with one tensor per lane and no compiled routes.
            state = list(x.split(1, dim=1))
            for p in net.placements:
                span = slice(p.lane, p.lane+p.w)
                state[span] = net.tiles[p.type](torch.cat(state[span], 1)).split(1, dim=1)
            torch.testing.assert_close(y, torch.cat(state, 1))
            grads = torch.autograd.grad(y.square().mean(), [x]+trace+list(net.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grads))

    def test_junction(self):
        net = TileGraph(4,12,4).double()
        x = torch.randn(7,12,4,dtype=torch.double,requires_grad=True)
        _, trace = net(x,return_trace=True)
        # D at lanes 3..6 takes one lane from A and three from D.
        i = next(i for i,p in enumerate(net.placements) if p.level == 2 and p.lane == 3)
        self.assertEqual(net.inputs[i], [1,2,2,2])
        grad, = torch.autograd.grad(trace[i][:,0].square().sum(), x)
        self.assertTrue((grad[:,2:8].square().sum((0,2)) > 0).all())
        self.assertEqual(grad[:,:2].abs().sum()+grad[:,8:].abs().sum(), 0)

    def test_learn_junction(self):
        # No projections: lane 3 must recover signals crossing the A/D junction.
        torch.manual_seed(298)
        model = TileGraph(4, 12, 4)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)

        def sample(n):
            x = torch.randn(n, 12, 4)
            return x, (x[:, 2] + x[:, 6]) / 2**0.5

        def loss(x, target):
            return (model(x)[:, 3] - target).square().mean()

        held, target = sample(512)
        curve = {}
        for step in range(201):
            if step % 50 == 0:
                with torch.no_grad():
                    curve[step] = loss(held, target).item()
            if step < 200:
                opt.zero_grad()
                loss(*sample(128)).backward()
                opt.step()
        self.assertLess(curve[200], 0.25 * curve[0])
        ablations = {}
        with torch.no_grad():
            for j in (2, 6):
                changed = held.clone()
                changed[:, j] = held[:, j].roll(1, dims=0)
                ablations[j] = loss(changed, target).item()
                self.assertGreater(ablations[j], 3 * curve[200])
        print(json.dumps(dict(held_mse=curve, permuted_lane_mse=ablations)))
