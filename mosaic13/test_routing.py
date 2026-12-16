"""Functional tests for exploratory address policies and the dev probe."""
import json
import sys
import hashlib
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

if __package__:
    from . import diagnose
    from .model import Config, Model
else:
    import diagnose
    from model import Config, Model


def make(kind, **values):
    torch.manual_seed(17)
    return Model(Config(kind=kind,vocab=32,seq=8,d=16,heads=2,hidden=24,**values))


class TestRouting(unittest.TestCase):
    def test_random(self):
        for seed in range(8):
            ffn = make("random_unique",seed=seed).ffn
            self.assertEqual(ffn.graph()["counts"],[3]*8)
            self.assertTrue(all(len(set(row))==4 for row in ffn.routes.tolist()))
            self.assertEqual(ffn.graph(), make("random_unique",seed=seed).ffn.graph())

    def test_learned(self):
        m, fixed = make("learned"), make("shared")
        ids = torch.arange(8)[None]
        y = m(ids)
        torch.testing.assert_close(y,fixed(ids))
        y.square().sum().backward()
        self.assertGreater(float(m.ffn.logits.grad.norm()),0)
        opt = torch.optim.AdamW(m.parameters(),lr=0.02)
        opt.step()
        m.eval()
        pred = m(ids)
        clone = make("learned")
        clone.load_state_dict(m.state_dict())
        clone.eval()
        torch.testing.assert_close(pred,clone(ids),rtol=0,atol=0)
        self.assertEqual(m.graph(),clone.graph())
        m.train()
        m(ids)
        self.assertEqual(int(m.ffn.visits.sum()),48)
        self.assertGreater(int(m.ffn.changes.sum()),0)

    def test_gradient_scaling(self):
        a,b = make("shared"),make("shared_mean")
        for m in (a,b):
            m(torch.arange(8)[None]).sum().backward()
        for (k,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            torch.testing.assert_close(p.grad,q.grad*(3 if k.startswith("ffn.bank") else 1))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            meta = b'{}'
            (data/"data.json").write_bytes(meta)
            np.arange(14,dtype="<u2").tofile(data/"dev.bin")
            np.array([0,4,14],dtype="<i8").tofile(data/"dev.idx")
            ckpt, out = data/"last.pt", data/"diagnose.json"
            m = make("shared")
            cfg = dict(model=vars(m.cfg),seed=17)
            torch.save(dict(model=m.state_dict(),config=cfg,step=10,
                            data_sha256=hashlib.sha256(meta).hexdigest()),ckpt)
            with patch.object(sys,"argv",["diagnose","--ckpt",str(ckpt),"--data",td,
                                          "--out",str(out),"--device","cpu"]):
                diagnose.main()
            report=json.loads(out.read_text())
            self.assertEqual(report["tokens"],11)
            self.assertEqual(report["counts"],[3]*8)
            self.assertEqual(len(report["interventions"]),17)
            self.assertEqual(report["interventions"][-1]["ppl_ratio"],1)
            self.assertLess(report["gradient_sum_error"],1e-6)


if __name__ == "__main__":
    unittest.main()
