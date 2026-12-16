import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from data import prepare
from train import batch_at, evaluate, run


class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = root = Path(folder.name)
        for name in ("train", "valid", "test"):
            (root / f"wiki.{name}.raw").write_text(
                f"\n = {name} = \nabc\n = = Section = = \nxyz\n = More {name} = \n0123456789\n",
                encoding="utf8")
        with redirect_stdout(io.StringIO()):
            prepare(root, 257, 0, 130013)

    def test_docs_and_mask(self):
        class Uniform(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(*x.shape, 257)
        result = evaluate(Uniform(), self.root, "dev", 3, 8, "cpu", False)
        lengths = np.diff(np.fromfile(self.root / "dev.idx", "<i8")) - 1
        self.assertEqual(len(lengths), 2)
        self.assertEqual([doc["n_tokens"] for doc in result["docs"]], lengths.tolist())
        self.assertAlmostEqual(result["nll_sum"], math.log(257)*sum(lengths), places=4)
        self.assertAlmostEqual(result["ppl"], 257, places=3)

    def test_wrap(self):
        x, y = batch_at(torch.arange(10), 2, 2, 4)
        self.assertEqual(x.tolist(), [[8,9,0,1],[2,3,4,5]])
        self.assertEqual(y.tolist(), [[9,0,1,2],[3,4,5,6]])

    def test_branches_and_resume(self):
        root = self.root
        for kind in ("dense", "shared", "tied", "hier", "flat", "evolve"):
            with self.subTest(kind=kind), redirect_stdout(io.StringIO()):
                cfg = dict(device="cpu", steps=30, batch=2, lr=.001, seed=17, eval_every=10,
                           model=dict(vocab=257,d=16,heads=2,layers=4,seq=8,hidden=32,ports=4,
                                      blocks=8,kind="shared" if kind=="evolve" else kind))
                if kind == "evolve":
                    cfg["evolution"] = {"random": False}
                full, partial = root/kind, root/(kind+"2")
                run(cfg, root, full)
                original = torch.save

                def crash_on_second(state, path):
                    if state["step"] == 20:
                        raise InterruptedError()
                    original(state, path)

                with patch("torch.save", crash_on_second), self.assertRaises(InterruptedError):
                    run(cfg, root, partial)
                run(cfg, root, partial, resume=True)
                a, b = (torch.load(path/"last.pt", weights_only=False) for path in (full,partial))
                for key, value in a["model"].items():
                    torch.testing.assert_close(value, b["model"][key], atol=0, rtol=0)
                journal = [json.loads(line) for line in (partial/"metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in journal if r["event"]=="dev"], [10,20,30])
                self.assertEqual(len(list(partial.glob("discarded-*.log"))),1)
                run(cfg, root, partial, test=True)
                self.assertEqual(json.loads((partial/"test.jsonl").read_text())["event"], "test")
