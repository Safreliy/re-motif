"""Exercise the shared Q generation deadline with synthetic queue packages only."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_chain
from queue_runner import atomic, hashed_bytes


class ChainBudgetTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.path = self.root / "manifest-chain.json"
        self.state = self.root / "chain-state.json"
        runner = self.root / "fake.py"
        runner.write_text("# runner is patched by the test\n", encoding="utf-8")
        runs = []
        for package in ("synth-shared-sql", "synth-dp6-sql", "synth-shared-python"):
            manifest = self.root / (package + ".json")
            atomic(manifest, {"package_id": package, "tasks": [
                {"case_id": "case-1", "mode": "main"}, {"case_id": "case-2", "mode": "main"},
            ]})
            runs.append({"package_id": package, "manifest": manifest.name,
                         "manifest_sha256": hashed_bytes(manifest)[1], "runner": runner.name,
                         "runner_sha256": hashed_bytes(runner)[1], "min_start_s": 300,
                         "process_timeout_s": 900})
        atomic(self.path, {"scope": "synthetic post-admission generation", "runs": runs,
                           "budget_s": 8400, "q_phase": "generation"})
        self.digest = hashed_bytes(self.path)[1]
        self.runs = runs
        self.start = 100_000
        self.deadline = self.start + 8400

    def checkpoint(self):
        atomic(self.state, {"chain_sha256": self.digest, "started_utc": "synthetic", "deadline": self.deadline,
                            "results": [{"package_id": self.runs[0]["package_id"], "status": "complete"}],
                            "status": "active", "current": None})

    def snapshot(self):
        return json.loads(self.state.read_bytes())

    def test_expired_before_resuming(self):
        self.checkpoint()
        with patch.object(run_chain.time, "time", return_value=self.deadline), patch.object(
            run_chain.subprocess, "run"
        ) as child:
            run_chain.run(self.root, self.path, self.digest)
        child.assert_not_called()
        state = self.snapshot()
        self.assertEqual(state["deadline"], self.deadline)
        self.assertEqual(state["status"], "stopped")
        self.assertEqual([x["package_id"] for x in state["omissions"]],
                         [x["package_id"] for x in self.runs[1:]])
        self.assertEqual(state["omissions"][0]["missing_case_ids"], ["case-1", "case-2"])

    def test_long_response_stops_at_remaining_budget(self):
        self.checkpoint()
        now = self.deadline - 360
        item = self.runs[1]

        def child_timeout(cmd, *, cwd, timeout, **kwargs):
            nonlocal now
            self.assertEqual(timeout, 360)
            self.assertEqual(cmd[cmd.index("--sha256") + 1], item["manifest_sha256"])
            self.assertEqual(float(cmd[cmd.index("--chain-deadline") + 1]), self.deadline)
            package = cwd / "queue" / item["package_id"]
            package.mkdir(parents=True)
            atomic(package / "case-00000.json", {"plan_sha256": item["manifest_sha256"],
                                                "row": {"case_id": "case-1", "stop": "eos"}})
            now += timeout
            raise subprocess.TimeoutExpired(cmd, timeout)

        with patch.object(run_chain.time, "time", side_effect=lambda: now), patch.object(
            run_chain.subprocess, "run", side_effect=child_timeout
        ) as child:
            run_chain.run(self.root, self.path, self.digest)
            run_chain.run(self.root, self.path, self.digest)
        child.assert_called_once()
        state = self.snapshot()
        self.assertEqual(state["deadline"], self.deadline)
        self.assertEqual(now, self.deadline)
        self.assertEqual(state["results"][1]["reason"], "Own chain process watchdog")
        self.assertEqual(list(state["results"][1]["partial_case_sha256"]), ["case-1"])
        self.assertEqual(state["results"][1]["missing_case_ids"], ["case-2"])
        self.assertEqual(state["omissions"][0]["package_id"], self.runs[2]["package_id"])

    def test_resume_cannot_use_an_insufficient_remainder(self):
        self.checkpoint()
        with patch.object(run_chain.time, "time", return_value=self.deadline - 100), patch.object(
            run_chain.subprocess, "run"
        ) as child:
            run_chain.run(self.root, self.path, self.digest)
        child.assert_not_called()
        self.assertEqual(self.snapshot()["deadline"], self.deadline)
        self.assertEqual([row["status"] for row in self.snapshot()["results"]], ["complete", "skipped", "skipped"])

    def test_generation_chain_refuses_an_nll_case(self):
        changed = self.root / self.runs[1]["manifest"]
        document = json.loads(changed.read_bytes())
        document["tasks"][0]["mode"] = "nll"
        atomic(changed, document)
        mixed = json.loads(self.path.read_bytes())
        mixed["runs"][1]["manifest_sha256"] = hashed_bytes(changed)[1]
        atomic(self.path, mixed)
        with patch.object(run_chain.subprocess, "run") as child:
            with self.assertRaisesRegex(RuntimeError, "cannot spend"):
                run_chain.run(self.root, self.path, hashed_bytes(self.path)[1])
        child.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_e_main_refusal_stops_other_layers_under_one_lease(self):
        specification = {"runs": self.runs, "e_main": True, "budget_s": 7200}
        for item, layer in zip(self.runs, (0, 20, 39), strict=True):
            path = self.root / item["manifest"]
            manifest = json.loads(path.read_bytes())
            manifest.update(stage="main", e02_layer=layer, preparation_sha256=self.digest)
            atomic(path, manifest)
            item["manifest_sha256"] = hashed_bytes(path)[1]
        atomic(self.path, specification)

        def refuse(cmd, **kwargs):
            self.assertEqual(float(cmd[cmd.index("--chain-deadline") + 1]), self.start + 7200)
            return subprocess.CompletedProcess(cmd, 1)

        with patch.object(run_chain.time, "time", return_value=self.start), patch.object(
            run_chain.subprocess, "run", side_effect=refuse
        ) as child:
            run_chain.run(self.root, self.path, hashed_bytes(self.path)[1])
        child.assert_called_once()
        state = self.snapshot()
        self.assertEqual(state["status"], "stopped")
        self.assertEqual(len(state["omissions"]), 2)
        self.assertIn("previous layer refused", state["stop_reason"])


if __name__ == "__main__":
    unittest.main()
