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
        for kind in ("dense", "shared", "tied", "hier", "flat", "two_stage"):
            with self.subTest(kind=kind), redirect_stdout(io.StringIO()):
                cfg = dict(device="cpu", steps=30, batch=2, lr=.001, seed=17, eval_every=10,
                           model=dict(vocab=257,d=16,heads=2,layers=4,seq=8,hidden=32,ports=4,
                                      blocks=8,kind=kind))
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

    def test_wall_and_single_campaign(self):
        import shutil
        from data import sha
        from freeze import freeze
        from reveal import reveal

        root = self.root
        cfg = dict(device="cpu", steps=100, batch=2, lr=.001, seed=101, wall_s=.05,
                   model=dict(vocab=257,d=16,heads=2,layers=4,seq=8,hidden=32,
                              blocks=8,kind="hier",stage_skip=True,stage_scale="dense"))
        work = root/"base"
        with redirect_stdout(io.StringIO()):
            run(cfg,root,work)
        rows=[json.loads(line) for line in (work/"metrics.jsonl").read_text().splitlines()]
        self.assertLess(rows[-1]["prior_step_s"],cfg["wall_s"])
        self.assertGreaterEqual(rows[-1]["train_s"],cfg["wall_s"])
        self.assertEqual(sum(r["event"]=="dev" for r in rows),1)
        sealed=root/"sealed"
        sealed.mkdir()
        files={}
        for ext in (".idx",".bin"):
            name="sealed"+ext
            shutil.copyfile(root/("dev"+ext),sealed/name)
            files[name]=sha(sealed/name)
        dev=rows[-2]
        self.assertEqual(len(dev["trace"]),dev["step"])
        self.assertEqual(dev["trace"][0][1],0.)
        self.assertEqual(dev["trace"][-1][0],dev["train_s"])
        elapsed=0.
        for current,lr in dev["trace"]:
            u=elapsed/cfg["wall_s"]
            factor=u/.05 if u<=.05 else .55+.45*math.cos(math.pi*(u-.05)/.95)
            self.assertAlmostEqual(lr,cfg["lr"]*factor)
            self.assertGreater(current,elapsed)
            elapsed=current
        manifest=dict(version=2,files=files,data_sha256=sha(root/"data.json"),docs=dev["docs"],
                      n_tokens=dev["n_tokens"])
        (sealed/"manifest.json").write_text(json.dumps(manifest))
        plan=root/"freeze.json"
        with self.assertRaises(ValueError):
            freeze(root,["base","BASE"],sealed,plan)
        digest=freeze(root,["base"],sealed,plan)
        with self.assertRaises(ValueError):
            reveal(root,sealed,plan,"0"*64)
        checkpoint=work/"last.pt"
        saved=checkpoint.read_bytes()
        checkpoint.write_bytes(saved+b".")
        with self.assertRaises(ValueError):
            reveal(root,sealed,plan,digest)
        checkpoint.write_bytes(saved)
        with redirect_stdout(io.StringIO()):
            reveal(root,sealed,plan,digest)
        result=json.loads((work/"sealed.jsonl").read_text())
        self.assertEqual(result["docs"],dev["docs"])
        with patch("reveal.evaluate_run",side_effect=AssertionError):
            reveal(root,sealed,plan,digest)
