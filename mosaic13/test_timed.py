import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

import timed
from data import prepare


class TimedTests(unittest.TestCase):
    def test_schedule_and_order(self):
        self.assertEqual(len(timed.JOBS), 12)
        self.assertEqual(timed.ORDER[29], timed.ORDER[17][::-1])
        for seed, kinds in timed.ORDER.items():
            self.assertEqual(set(kinds), set(timed.ORDER[17]))
        for t, lr in [(0,0), (1.2,.0015), (2.4,.003), (25.2,.00165), (48,.0003)]:
            self.assertAlmostEqual(timed.lr_at(t), lr)

    def test_boundary(self):
        model = timed.Model(timed.Config(vocab=257,d=16,layers=2,hidden=32,heads=2,seq=8))
        opt = torch.optim.AdamW(model.parameters())
        for stop in (48.,48.01):
            clock = iter([100., 101., 102.4, 147.99, 100.+stop])
            row = timed.fit(model, opt, torch.arange(100), 2, 8, False, clock.__next__)
            self.assertEqual(row["step"],4)
            self.assertEqual(row["tokens"],64)
            self.assertAlmostEqual(row["before_last_s"],47.99)
            self.assertAlmostEqual(row["overshoot_s"],stop-48.)
            self.assertAlmostEqual(row["trace"][2][1],.003)
            self.assertAlmostEqual(row["tokens_s"],64/stop)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for split in ("train","valid","test"):
                (root/f"wiki.{split}.raw").write_text(f"= {split} =\n"+"abcdef"*1500)
            prepare(root, 257, 0, 130013)
            config = timed.Config
            def tiny(**kw):
                return config(**kw, vocab=257, d=16, layers=2, heads=2, seq=8)
            with patch.object(timed,"Config",tiny), patch.object(timed,"BUDGET",.001):
                for job in list(timed.JOBS)[:4]:
                    row = timed.run(job,root,root,"cpu")
                    result = json.loads((root/(job+".jsonl")).read_text())
                    self.assertLess(result["before_last_s"], .001)
                    self.assertGreaterEqual(result["train_s"], .001)
                    self.assertEqual(len(result["trace"]),row["step"])
                    self.assertEqual(len(result["docs"]),1)
                    self.assertEqual(result["event"],"dev")
                    with self.assertRaises(FileExistsError):
                        timed.run(job,root,root,"cpu")
                (root/"train.bin").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"changed data"):
                    timed.run("shared_29", root, root, "cpu")
