import hashlib
import random
import unittest

import torch

from retrieval import Config, Model, embed, metrics, pairs, similarity, unique_tail


class RetrievalTests(unittest.TestCase):
    def test_exclude(self):
        docs = [f"= {i} =\nbody{i}" for i in range(2300)]
        order = list(docs)
        random.Random(17).shuffle(order)
        excluded = {hashlib.sha256(order[-1].encode()).digest()}
        audit = {}
        tail = list(unique_tail(docs,dict(seed=17,splits=dict(train=dict(docs=2100))),excluded,audit))
        self.assertEqual(tail,[d.split("\n")[1] for d in order[2100:-1]])
        self.assertEqual(audit["overlap"],0)
        self.assertEqual(audit["skipped"],1)

    def test_windows(self):
        pair = list(pairs(["a","b","c"], lambda texts: [range(320),range(320),range(100)]))
        self.assertEqual(pair,[(tuple(range(64)),tuple(range(256,320)))])

    def test_ranks(self):
        out = metrics(torch.eye(12))
        self.assertEqual(out["mrr"],1)
        self.assertEqual(metrics(torch.ones(12,12))["r10"],0)

    def test_shapes(self):
        m = Model(Config(vocab=257,d=16,heads=2,layers=2,seq=64,hidden=32,kind="shared"))
        batch = torch.randint(0,257,(4,2,64))
        sim = similarity(m,batch)
        expected = embed(m,batch[:,0]) @ embed(m,batch[:,1]).T
        torch.testing.assert_close(sim,expected)
        sim.sum().backward()
        self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_prepare_end_to_end(self):
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from data import prepare as prepare_lm, sha
        from retrieval import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = random.Random(91)
            docs = [f"= {i} =\n" + rng.randbytes(320).hex() + "\n" for i in range(3250)]
            (root/"wiki.train.raw").write_text("".join(docs))
            order = docs.copy()
            random.Random(17).shuffle(order)
            (root/"wiki.valid.raw").write_text(order[-1])
            (root/"wiki.test.raw").write_text(order[-2])
            prepare_lm(root, 320, 1, 17)
            prepare(root)
            result = json.loads((root/"retrieval.json").read_text())
            self.assertEqual(result["source"], sha(root/"data.json"))
            self.assertEqual(result["audit"]["excluded"], 2050)
            self.assertEqual(result["audit"]["skipped"], 2048 - 64 + 2)
            self.assertEqual(result["train"], 176)
            spans = np.fromfile(root/"retrieval.bin", dtype="<u2").reshape(-1,64)
            self.assertEqual(len(np.unique(spans, axis=0)), 2400)
            prepare(root)
            self.assertEqual(result["sha256"], sha(root/"retrieval.bin"))
            (root/"wiki.valid.raw").write_text("altered")
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                prepare(root)
