"""Run with python -m unittest discover -s mosaic18 -p test_optim_a.py."""
import copy
import unittest
import torch
from train import build_model, loss
from optim_a import make_optimizer, set_lr, group_summary
from probe_a import probe_step


class TestAdam(unittest.TestCase):
    def test_rates(self):
        model = build_model("bank:matrix_gate", d=16, hidden=48, heads=2, context=8)
        opt = make_optimizer(model, .00075, False, .00025, .001)
        self.assertEqual(group_summary(opt)["shared"]["params"], 3*6*16*16)
        self.assertEqual(group_summary(opt)["local"]["params"], 12*16)
        set_lr(opt, .000375)
        for g in opt.param_groups:
            self.assertAlmostEqual(g["lr"], dict(shared=.000125, local=.0005,
                                                  rest=.000375)[g["role"]])

    def test_step(self):
        for variant in ("narrow", "bank:matrix", "bank:matrix_gate"):
            model = build_model(variant, d=16, hidden=48, heads=2, context=8)
            ref = copy.deepcopy(model)
            opt = make_optimizer(model, .0005, False)
            baseline = torch.optim.AdamW(ref.parameters(), lr=.0005, betas=(.9,.95),
                                         weight_decay=.1, fused=False)
            x, y = torch.randint(4096, (2, 2, 8))
            for _ in range(2):
                for m, o in [(model, opt), (ref, baseline)]:
                    o.zero_grad(set_to_none=True)
                    loss(m, x, y, False).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                baseline.step()
                result = probe_step(model, opt, x, y, False, loss)
                self.assertEqual(len(opt.state), len(list(model.parameters())))
                for p, q in zip(model.parameters(), ref.parameters()):
                    torch.testing.assert_close(p, q, atol=0, rtol=0)
                if variant != "narrow":
                    self.assertEqual(len(result["depth"]["D"]["pairs"]), 6)
                    self.assertIn("shared", result["groups"])
                else:
                    self.assertIn("private", result["groups"])
                self.assertAlmostEqual(result["fixed_loss"], loss(ref,x,y,False).item())
