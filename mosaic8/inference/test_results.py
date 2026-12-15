"""CPU integrity checks on committed D artifacts. No access to the source weights."""
import gzip
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from .artifact import REVISION, sha256
from .storage import scenarios
from .ledger import ledger
from .selection import build
from .mask_delta import read_mask, canonical, pack, unpack
from .energy import windows


ROOT = Path(__file__).parent / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class PreservedRTX(unittest.TestCase):
    def test_recipes(self):
        masks = list(ROOT.rglob("*.mask.pt"))
        self.assertTrue(masks)
        for path in masks:
            raw = path.name.removesuffix(".mask.pt")
            info = read(path.with_name(raw+".json"))
            with self.subTest(path=path):
                self.assertEqual(info["recipe"]["sha256"], sha256(path))
                self.assertEqual(info["recipe"]["bytes"], path.stat().st_size)
                mask = torch.load(path, weights_only=True, map_location="cpu")
                self.assertEqual(mask["revision"], REVISION)
                self.assertEqual(mask["map_sha256"], info.get("map_sha256"))
                manifest = json.loads(gzip.decompress(path.with_name(raw+".mask.json.gz").read_bytes()))
                rows = {r["layer"]: r for r in manifest["layers"]}
                self.assertEqual(len(rows), len(mask["rows"]))
                for i, n, bits, bias in mask["rows"]:
                    indices = np.flatnonzero(np.unpackbits(bits.numpy(), count=n) == 0)
                    self.assertEqual(indices.tolist(), rows[i]["removed"])
                    self.assertEqual(n-len(indices), rows[i]["after"])
                    self.assertEqual(len(bias), 1024)
                    self.assertTrue(bias.isfinite().all())
                    if "gains" in mask:
                        self.assertEqual(len(mask["gains"][i]), n-len(indices))
                        self.assertTrue(mask["gains"][i].isfinite().all())

    def test_reload(self):
        folder = ROOT/"d5"
        reloads = read(folder/"reload.json")
        self.assertEqual(len(reloads), 3)
        for name, row in reloads.items():
            exported = read(folder/(Path(name.replace("\\", "/")).stem+".json"))["export"]
            for key in ("sha256", "bytes", "state_bytes", "ffn_linear_bytes"):
                self.assertEqual(exported[key], row[key])
            self.assertEqual(row["max_abs"], 0.)

    def test_selected_reload(self):
        row, = read(ROOT/"ddeploy/reload.json").values()
        model = read(ROOT/"ddeploy/bias.json")
        for key in ("state_bytes", "sha256", "bytes", "ffn_linear_bytes", "parameter_count"):
            self.assertEqual(row[key], model["export"][key])
        initial = read(ROOT/"d8b/s17.L48/adaptivekd-43.75.json")
        self.assertEqual(initial["fixed"], model["fixed"])
        self.assertEqual(row["max_abs"], 0.)
        self.assertEqual(model["recipe"]["sha256"], initial["recipe"]["sha256"])

    def test_delta(self):
        for row in read(ROOT/"d11-delta.json"):
            base_path = ROOT/"d8a"/f"s{row['seed']}.L48"/(row["variant"]+".mask.pt")
            target_path = ROOT/"d11"/base_path.parent.name/base_path.name
            delta_path = target_path.with_suffix(".m8d")
            target, base = read_mask(target_path), read_mask(base_path)
            self.assertEqual(sha256(delta_path), row["delta_sha256"])
            self.assertEqual(delta_path.stat().st_size, row["delta_bytes"])
            self.assertLess(row["delta_bytes"], row["compressed_full_bytes"])
            for x in (read_mask(delta_path, base_path), unpack(pack(target))):
                self.assertEqual(canonical(x), canonical(target))
                self.assertEqual(x["map_sha256"], target["map_sha256"])
            with self.assertRaises(ValueError):
                unpack(delta_path.read_bytes(), target)

    def test_budget(self):
        ledger = read(ROOT/"storage.json")
        self.assertEqual(list(scenarios(read(ROOT/"storage-input.json"))), ledger)
        for row in ledger:
            self.assertEqual(row["total"], sum(row[k] for k in (
                "index", "tokenizer", "shared_encoder", "extra_doc_encoder", "domain_files", "shared_recipe")))

    def test_selected_budget(self):
        table = read(ROOT/"ledger.json")
        self.assertEqual(table, list(ledger()))
        for row in table:
            self.assertEqual(row["total"], sum(row[k] for k in (
                "index", "tokenizer", "shared_encoder", "extra_doc_encoder", "domain_files", "shared_recipe")))
            self.assertEqual(row["index"], row["pg"]*50655360 + row["fiqa"]*236085376)
            self.assertLess(row["ffn_inside_active"], row["active_weights"])
            self.assertLessEqual(row["corrections_inside_files"], row["domain_files"])
        combo = next(r for r in table if r["name"]=="C/E+D" and r["n"]==2)
        self.assertEqual(combo["domain_files"], 20074+364007)
        self.assertEqual(combo["shared_recipe"], 63279)
        self.assertEqual(combo["active_weights"], 1135509504-35840*2049*2)

    def test_energy_counter(self):
        root = ROOT/"d8e"
        measured = windows(root, root/"power.csv")
        self.assertEqual(len(measured), 8)
        self.assertEqual(measured, read(root/"energy.json"))
        for seed in (18,19):
            path = ROOT/"d8extra"/f"s{seed}.L48"
            measured = windows(path, path.parent/"power.csv")
            self.assertEqual(len(measured), 4)
            self.assertEqual(measured, read(path/"energy.json"))

    def test_repeat_ranks(self):
        report = read(ROOT/"dev-replay.json")
        path = ROOT/"d_pilot.json"
        self.assertEqual(sha256(path), report["plan_sha256"])
        for v in read(path)["variants"]:
            for r in v["records"]:
                row = report["runs"][r["tag"]]
                for d, expected in r["expected_dev"].items():
                    self.assertEqual(row["fixed"][d+".dev"]["ranks_sha256"], expected["ranks_sha256"])
        delta = read(ROOT/"delta-replay.json")
        self.assertEqual(delta["recipe"]["sha256"], sha256(ROOT/"d11/s17.L48/variance-18.75.mask.m8d"))
        parent = read(ROOT/"d11/s17.L48/variance-18.75.json")
        self.assertEqual(parent["fixed"]["fiqa.dev"]["ranks_sha256"],
                         delta["fixed"]["fiqa.dev"]["ranks_sha256"])

    def test_screen(self):
        plan = build()
        eligible = [r for r in plan["screen"] if min(r["delta_ndcg10"].values()) >= -.01]
        primary = max(eligible, key=lambda r: r["median_qps"])["name"]
        self.assertEqual(primary, plan["primary"])
        self.assertEqual([v["id"] for v in plan["variants"] if v["role"] == "primary"], [primary])
        ids = {v["id"] for v in plan["variants"]}
        for variant in plan["variants"]:
            self.assertIn(variant["comparison"], ids | {"paired FP16 baseline"})
            self.assertEqual(variant["seeds"], [r["seed"] for r in variant["records"]])

    def test_matched_timings(self):
        folders = [*ROOT.glob("d8extra/s*"), *ROOT.glob("d8L/s*"), *ROOT.glob("d13/s*")]
        if (ROOT/"d8e").is_dir():
            folders.append(ROOT/"d8e")
        self.assertGreaterEqual(len(folders), 3)
        for folder in folders:
            cfg = read(folder/"config.json")["args"]
            expected = {}
            for arg in cfg["recipes"]:
                key, rel = arg.split("=", 1)
                expected[key] = sha256(ROOT/rel.replace("\\", "/"))
            streams = {}
            for i in range(cfg["rounds"]):
                names = cfg["variants"][::-1] if i % 2 else cfg["variants"]
                t = 0
                for tag in names:
                    row = read(folder/(tag+(f".r{i}" if i else "")+".json"))
                    if tag in expected:
                        self.assertEqual(row["recipe"]["sha256"], expected[tag])
                    for mode in ("single", "large"):
                        m = row[mode]
                        self.assertGreater(m["start_unix"], t)
                        t = m["end_unix"]
                        self.assertEqual(m["tokens_sha256"], streams.setdefault(mode, m["tokens_sha256"]))
                        self.assertEqual(row[mode+"_replay_max_abs"], 0.)
                        self.assertEqual(m["length"], cfg["length"])
                        n = m["batch"] * m["throughput_steps"]
                        self.assertAlmostEqual(m["queries_per_s"], n / m["throughput_s"])
                        if m["board_J_1k"] is not None:
                            self.assertAlmostEqual(m["board_J_1k"], (m["board_end_mJ"] - m["board_start_mJ"])/n)


if __name__ == "__main__":
    unittest.main()
