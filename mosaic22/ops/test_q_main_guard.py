"""Exercise the two Q queue profiles using only synthetic rows and outputs."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import queue_runner as queue

PROFILE = "a" * 64
INPUT = "b" * 64
TARGET = "c" * 64


class QMainGuard(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.package = self.root / "queue" / "q-main"
        self.package.mkdir(parents=True)
        self.plan = dict(stage="main", package_id="q-main", profile_sha256=PROFILE, protocol_sha256=PROFILE,
                         proof_sha256=PROFILE, command=["synthetic"], mode="generation", require_match=False,
                         timeout_s=180, startup_s=120, series_s=8400, required_tokens=64, planned_tasks=3)
        replacement = patch.object(queue, "Worker")
        self.addCleanup(replacement.stop)
        self.worker = replacement.start()
        self.child = self.worker.return_value
        self.child.proc.pid = 123
        disk = patch.object(queue.shutil, "disk_usage", return_value=SimpleNamespace(free=2**40))
        self.addCleanup(disk.stop)
        disk.start()

    def rows(self, nll, sizes):
        result = []
        for i, size in enumerate(sizes):
            row = {"case_id": f"fixture-{i}", "input_sha256": INPUT, "mode": "main", "open": False}
            if nll:
                row.update(mode="nll", scored_tokens=size, target_token_sha256=TARGET)
            result.append(row)
        return result

    def output(self, task):
        result = dict(task, elapsed_s=2, wall_s=2, stop="eos", tokens=5, output_token_sha256=TARGET)
        if task["mode"] == "nll":
            result.update(stop="fixed", tokens=task["scored_tokens"], measurement="fixed_reference_answer_nll",
                          nll_sum=1.5)
        return result

    def prior(self, nll=False, tamper=None):
        stage = "bounded" if nll else "pilot"
        folder = self.root / "queue" / stage
        folder.mkdir()
        tasks = [dict(t, open=True) for t in self.rows(nll, (1, 4, 17))]
        prior = {**self.plan, "stage": stage, "package_id": stage, "tasks": tasks}
        if nll:
            prior["required_tokens"] = 17
        manifest_path = self.root / "prior-manifest.json"
        queue.atomic(manifest_path, prior)
        manifest_sha = queue.hashed_bytes(manifest_path)[1]
        receipts = []
        for i, task in enumerate(tasks):
            row = self.output(task)
            if tamper is not None and i == 1:
                tamper(row)
            path = folder / queue.case_name(i)
            queue.atomic(path, {"plan_sha256": manifest_sha, "row": row})
            receipts.append(queue.hashed_bytes(path)[1])
        path = folder / "terminal.json"
        queue.atomic(path, {**prior, "status": "complete", "plan_sha256": manifest_sha, "receipts": receipts,
                            "missing": [], "timeouts": []})
        self.plan["prior"] = {"terminal": path.relative_to(self.root).as_posix(),
                              "sha256": queue.hashed_bytes(path)[1], "manifest": manifest_path.name}
        self.plan["tasks"] = self.rows(nll, (2, 8, 24))
        if nll:
            self.plan.update(reference_nll=True, required_tokens=24, series_s=3600)
        self.child.request.side_effect = lambda task, limit: self.output(task)

    def run_queue(self, deadline=None):
        queue.validate(self.plan)
        return queue.run(self.root, self.package, self.plan, PROFILE, deadline)

    def test_generation_binds_three_open_pilot_requests(self):
        self.prior()
        self.assertEqual(self.run_queue(), "complete")
        self.assertEqual(self.child.request.call_count, 3)

    def test_reference_open_and_main_can_have_different_target_counts(self):
        self.prior(nll=True)
        self.assertEqual(self.run_queue(), "complete")
        self.assertEqual(self.child.request.call_count, 3)

    def test_reference_rejects_replaced_open_target(self):
        self.prior(nll=True, tamper=lambda row: row.update(output_token_sha256=INPUT))
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()

    def test_reference_expired_lease_is_sticky(self):
        self.prior(nll=True)
        with patch.object(queue.time, "time", return_value=10_000):
            self.assertEqual(self.run_queue(10_010), "stopped")
            self.assertEqual(self.run_queue(20_000), "stopped")
        self.worker.assert_not_called()

    def test_resume_rejects_one_wrong_saved_reference_count(self):
        self.prior(nll=True)
        row = copy.deepcopy(self.output(self.plan["tasks"][0]))
        row["tokens"] += 1
        queue.atomic(self.package / queue.case_name(0), {"plan_sha256": PROFILE, "row": row})
        self.assertEqual(self.run_queue(), "stopped")
        result = json.loads((self.package / "terminal.json").read_bytes())
        self.assertIn("exact prompt or target binding", result["reason"])
        self.worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
