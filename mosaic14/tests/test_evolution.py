"""Run from mosaic14 with python -m unittest discover -s tests -p test_evolution.py."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from model import Model, Config
from evolution import Evolution, gradient_choice


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)
        self.cfg = Config(kind="evolution", stage_skip=True, stage_scale="dense",
                          d=16, heads=2, seq=8, hidden=32, vocab=32)
        torch.manual_seed(223)
        self.train = torch.randint(32, (600,))
        self.x = self.train[:16].view(2, 8)

    def make(self, rule):
        torch.manual_seed(123)
        m = Model(self.cfg)
        e = Evolution(m, 4, 223, rule)
        e.bind(self.train, 2, 8, False)
        o = torch.optim.AdamW(m.parameters(), lr=.003, betas=(.9, .95))
        return m, e, o

    def step(self, m, o):
        o.zero_grad(set_to_none=True)
        m(self.x).square().mean().backward()
        o.step()

    def test_identity(self):
        m, e, _ = self.make("loss")
        torch.manual_seed(123)
        baseline = Model(replace(self.cfg, kind="hier"))
        self.assertTrue(torch.equal(m(self.x), baseline(self.x)))
        self.assertEqual(m.budget()["params"] - baseline.budget()["params"], 2*3*16*8)
        with self.assertRaises(ValueError):
            e.bind(self.train[:200], 2, 8, False)

    def test_control_and_lineage(self):
        reference = None
        for rule in ("unchanged", "loss", "gradient", "random"):
            m, e, o = self.make(rule)
            first = None
            for step in range(1,5):
                self.step(m, o)
                old = deepcopy((m.state_dict(), o.state_dict()))
                logits = m(self.x)
                events = e.after_step(step, o)
                if step == 3:
                    self.assertEqual(events, [])
                    continue
                event, = events
                self.assertTrue(torch.equal(logits, m(self.x)))
                if rule == "unchanged" or step == 4:
                    torch.testing.assert_close((m.state_dict(), o.state_dict()), old, rtol=0, atol=0)
                if step == 4:
                    self.assertEqual(len(event["nll"]), len(e.lineage))
                    break
                self.assertEqual(len(event["probes"]), 24 if step == 1 else 21)
                if step == 1:
                    if reference is None:
                        reference = event["probes"]
                    self.assertEqual(reference, event["probes"])
                if rule == "unchanged":
                    continue
                self.assertEqual(event["selected"], event["choices"][rule])
                if rule == "loss":
                    self.assertEqual(event["probes"][event["selected"]]["nll"],
                                     min(x["nll"] for x in event["probes"]))
                edge = e.lineage[-1]
                if first is None:
                    first = edge["parent"]
                else:
                    self.assertNotEqual(first, edge["parent"])
                a, b = edge["parent"], edge["child"]
                self.assertEqual(m.ffn.routes.unique().numel(), 8 + step)
                for p in (m.ffn.bank.up, m.ffn.bank.down):
                    self.assertEqual(o.state[p]["step"].item(), step)
                    for tensor in (p, o.state[p]["exp_avg"], o.state[p]["exp_avg_sq"]):
                        self.assertTrue(torch.equal(tensor[a], tensor[b]))

    def test_resume(self):
        m, e, o = self.make("loss")
        self.step(m, o)
        e.after_step(1, o)
        m2, e2, o2 = self.make("loss")
        for obj, dest in zip((m, e, o), (m2, e2, o2)):
            dest.load_state_dict(deepcopy(obj.state_dict()))
        def resume(model, evo, opt):
            self.step(model, opt)
            event, = evo.after_step(2, opt)
            event.pop("seconds")
            return event
        self.assertEqual(resume(m,e,o), resume(m2,e2,o2))
        torch.testing.assert_close(m.state_dict(), m2.state_dict(), rtol=0, atol=0)

    def test_gradient(self):
        g = torch.tensor([[1., -1., -.5], [-1., 1., .5], [-.5, .5, 1.]])
        result = gradient_choice({0: [0,1,2]}, [g,g,-g])
        self.assertEqual(result["site"], 0)
        self.assertEqual(result["anchors"], [0,1])

    def test_layer_norm_with_causal_rollback(self):
        self.cfg = replace(self.cfg, stage_norm="layer")
        m, e, o = self.make("loss")
        torch.manual_seed(123)
        baseline = Model(replace(self.cfg, kind="hier"))
        self.assertTrue(torch.equal(m(self.x), baseline(self.x)))
        e.causal = True
        e.bind(self.train.repeat(6), 2, 8, False)
        self.step(m, o)
        plain, ctrl, opt = self.make("loss")
        ctrl.bind(self.train.repeat(6), 2, 8, False)
        self.step(plain, opt)
        ev, = e.after_step(1, o)
        ref, = ctrl.after_step(1, opt)
        self.assertEqual(ev["selected"], ref["selected"])
        trials = ev["causal"]["trials"]
        self.assertEqual(trials[0]["nll"], trials[-1]["nll"])
        self.assertEqual(len(trials[1]["pruned_nll"]), 8)
        torch.testing.assert_close((m.state_dict(),o.state_dict()),
                                   (plain.state_dict(),opt.state_dict()), rtol=0, atol=0)
