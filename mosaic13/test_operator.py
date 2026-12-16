"""CPU-only integrity checks for the study plans and preserved launch records."""
import json
import tempfile
import unittest
from pathlib import Path

import batch_inference
import extra_plans
import manifest
import reconcile
import runtime


ROOT = Path(__file__).resolve().parent


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads((ROOT/"matrix.json").read_text())

    def test_gpu_launch_scripts(self):
        hashes = manifest.parse(ROOT / "raw/gpu_followup.sha256")
        scripts = ROOT / "raw/operator"
        refs = {p.name: hashes[p.name] for p in scripts.glob("*.ps1")}
        self.assertEqual(len(refs), 6)
        manifest.check(scripts, refs)

    def test_gpu_plans(self):
        hashes = manifest.parse(ROOT / "raw/gpu_followup.sha256")
        plans = {k: v for k, v in hashes.items() if k.endswith(".json")}
        self.assertEqual(len(plans), 12)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            extra_plans.main(folder)
            self.assertEqual(set(plans), {p.name for p in folder.glob("*.json")})
            manifest.check(folder, plans)

    def test_long_b(self):
        jobs = extra_plans.long_b(self.source)["jobs"]
        self.assertEqual(len(jobs), 6)
        for name, cfg in jobs.items():
            base = self.source["jobs"][name.removeprefix("long_")]
            self.assertEqual(cfg, dict(base, steps=8192, eval_every=1024, save=False))
            self.assertNotIn("operation_seed", cfg["evolution"])

    def test_inference_schedule(self):
        plan = list(batch_inference.commands(self.source["jobs"]))
        self.assertEqual(len(plan), 6)
        expected = [(17,16), (17,64), (29,64), (29,16), (43,16), (43,64)]
        for cmd, (seed, batch) in zip(plan, expected):
            prior = runtime.read(ROOT / f"raw/runs/bench_{seed}.jsonl")
            self.assertEqual(cmd[2:11], ["runs/"+r["run"] for r in prior if r["round"] == 0])
            self.assertEqual(cmd[-1], f"batched/b{batch}_{seed}.jsonl")
            self.assertEqual(int(cmd[cmd.index("--batch")+1]), batch)
            for option in ("prompt", "decode", "rounds", "repeat", "warmup"):
                old = len(prior)//9 if option=="rounds" else prior[0][option]
                self.assertEqual(int(cmd[cmd.index("--"+option)+1]), old)

    def test_seed_pairings(self):
        main = self.source["jobs"]
        repeats = extra_plans.repeats(self.source)["jobs"]
        self.assertEqual(len(repeats), 30)
        for seed in (61, 73, 89):
            for name in ("dense", "narrow", "independent", "shared", "tied",
                         "evo", "evo_random", "flat", "hier"):
                base = dict(main[name+"_17"], seed=seed, save=False)
                self.assertEqual(base, repeats[f"{name}_{seed}"])
            self.assertIn("motif_routes", repeats[f"auto_{seed}"]["model"])
            self.assertNotIn("motif_routes", repeats[f"flat_{seed}"]["model"])

    def test_capacity(self):
        for builder in (extra_plans.scale, extra_plans.longer, extra_plans.widths):
            jobs = builder(self.source)["jobs"]
            sizes = set()
            for key, cfg in jobs.items():
                c = cfg["model"]
                layers = c.get("layers", 6)
                ports = c.get("ports", 4)
                if c["kind"] in ("dense", "independent"):
                    width = layers*c["hidden"]
                else:
                    width = c["blocks"] * c["hidden"]//ports
                sizes.add(width)
                self.assertEqual(cfg["batch"], 32)
                self.assertEqual(cfg["lr"], .003)
            self.assertEqual(len(sizes), 2)

    def test_alternate_motif(self):
        remaining = extra_plans.alt(self.source)["jobs"]
        base = extra_plans.repeats(self.source)["jobs"]
        for seed in (61, 73, 89):
            cfg = remaining[f"alt_{seed}"]
            ref = base[f"auto_{seed}"]
            routes = cfg["model"].pop("motif_routes")
            original = ref["model"].pop("motif_routes")
            self.assertEqual(cfg, ref)
            self.assertNotEqual(routes, original)
            self.assertEqual(routes[1], routes[2])
            self.assertEqual(sorted(sum(routes, [])), sorted(sum(original, [])))

    def test_matched(self):
        jobs = extra_plans.matched(self.source)["jobs"]
        refs = {**self.source["jobs"], **extra_plans.repeats(self.source)["jobs"]}
        self.assertEqual(len(jobs), 6)
        for key, cfg in jobs.items():
            ref = refs[key.replace("_matched_", "_random_")]
            op = cfg["evolution"].pop("operation_seed")
            self.assertTrue(cfg["evolution"]["random"])
            self.assertEqual(op // 10000, cfg["seed"])
            self.assertEqual(cfg, dict(ref, save=False))

    def test_lowlr(self):
        source = json.loads((Path(__file__).parent / "matrix.json").read_text())
        new = extra_plans.lowlr(source)["jobs"]
        self.assertEqual(len(new), 15)
        for key, cfg in new.items():
            ref = source["jobs"][key.removeprefix("lowlr_")]
            self.assertEqual(cfg, dict(ref, lr=ref["lr"]/2, save=False))

    def test_both(self):
        source = json.loads((Path(__file__).parent / "matrix.json").read_text())
        base = extra_plans.mechanisms(source)["jobs"]
        new = extra_plans.both(source)["jobs"]
        self.assertEqual(len(new), 6)
        for key, cfg in new.items():
            expected = base[key.replace("_both_", "_skip_")]
            expected["model"]["stage_scale"] = "dense"
            self.assertEqual(cfg, expected)

    def test_device_samples(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root)/"samples.csv"
            self.assertIsNone(runtime.device_samples(f, []))
            f.write_text("utc,util_percent,used_MiB,temperature_C,power_W\n"
                         "1970-01-01T00:00:01.0000000Z,90, 900,60,200.2\n"
                         "1970-01-01T00:00:16.0000000Z,98, 800,70,250.2\n"
                         "1970-01-01T00:00:31.0000000Z,0, 500,45,25.7\n")
            samples = runtime.device_samples(f, [(0, 20), (10, 25)])
            self.assertEqual(samples["count"], 3)
            self.assertEqual(samples["samples_during_jobs"], 2)
            self.assertEqual(samples["median_util_during_jobs_pct"], 94)
            self.assertEqual(samples["max_used_mib"], 900)
            self.assertEqual(samples["max_gap_s"], 15)
            self.assertIsNone(runtime.device_samples(f, [])["median_util_during_jobs_pct"])

    def test_coverage(self):
        seconds, gaps = runtime.coverage([(2, 6), (1, 3), (4, 5), (9, 11)])
        self.assertEqual(seconds, 7)
        self.assertEqual([g["seconds"] for g in gaps], [3])

    def test_hash_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "model.py").write_bytes(b"study")
            sha = manifest.digest(folder, "model.py")
            source = folder / "hashes.txt"
            source.write_text(f"{sha}  model.py\n")
            manifest.check(folder, manifest.parse(source))
            (folder / "model.py").write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                manifest.check(folder, manifest.parse(source))
            for unsafe in ("../foo", "/foo", "foo:bar", "foo\\bar"):
                with self.assertRaises(ValueError):
                    manifest.local_path(folder, unsafe)
            source.write_text(f"{sha}  model.py\n" * 2)
            with self.assertRaises(ValueError):
                manifest.parse(source)

    def test_reconcile_is_idempotent(self):
        raw = ROOT/"raw"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            target = folder/"runs/narrow_43/metrics.jsonl"
            target.parent.mkdir(parents=True)
            old = (raw/"interrupt_narrow43.jsonl").read_bytes()
            (folder/"interrupt_narrow43.jsonl").write_bytes(old)
            expected = (raw/"runs/narrow_43/metrics.jsonl").read_bytes()
            rows = expected.splitlines(keepends=True)
            resume, = [i for i,r in enumerate(rows) if json.loads(r)["event"] == "resume"]
            target.write_bytes(old+b"".join(rows[resume:]))
            for _ in range(2):
                reconcile.reconcile(folder)
                self.assertEqual(target.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
