import unittest
from pathlib import Path
import tempfile
import json
from mosaic8.audit.ce_scores import results, timing, DOMAINS
from mosaic8.audit.confirmatory import Cohort


class TestCrossover(unittest.TestCase):
    def test_paired_outside(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            docs = [str(i) for i in range(51)]
            labels = {"q": dict(family="f", lang="en", pos=["0"])}
            groups = {d: Cohort(d, labels, docs) for d in DOMAINS}
            variants = [{"id": "ce_base", "role": "baseline"}]
            for source in DOMAINS:
                for name in ("5r_both_contrast", "5r_random_gain_contrast", "9_paired",
                             "9_independent", "9_lora"):
                    variants.append(dict(id=f"ce_{source}{name}", role="extra"))
            for name in ("axes_only", "axes_only_q2", "lora", "lora_q2"):
                variants.append(dict(id=f"ce_fiqa6r_{name}", role="extra"))
            def file(name, seed, win):
                path = folder / f"{name}.{seed}.jsonl"
                path.write_text(json.dumps({"id": "q", "ranked": docs[:50] if win else docs[1:]}))
                return path

            for domain, g in groups.items():
                for item in variants:
                    name = item["id"]
                    win = ((domain == "pg" and name != "ce_base")
                           or (domain == "fiqa" and name != "ce_pg5r_both_contrast"))
                    runs = (0,) if name == "ce_base" else (81,82,83)
                    g.add(name, {seed: file(name + domain, seed, win) for seed in runs}, "i")
            primary = {d: dict(address=dict(id=f"ce_{d}5r_both_contrast", bytes=20),
                               lora=dict(id=f"ce_{d}9_lora", bytes=100)) for d in DOMAINS}
            output = results(groups, primary, {"variants": variants})
            pg = output["gates"]["pg"]
            self.assertFalse(pg["criteria"]["outside"])
            self.assertTrue(pg["criteria"]["superior"])
            self.assertFalse(pg["passed"])
            self.assertEqual(output["interactions"]["both_contrast"]["ndcg10"]["interaction"], 1.)

    def test_switch(self):
        row = dict(samples=[1., 2., 3.], p50=2., p95=2.9)
        self.assertEqual(timing({r"ce\pg": row}), {"ce/pg": [2., 2.9]})
        with self.assertRaises(AssertionError):
            timing({"k": {**row, "p50": 1.}})
