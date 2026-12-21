"""Exercise the E main block with synthetic preparation, cases and resource readings."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import queue_runner as queue

MARKS = ("coef", "down", "gate", "links", "mask", "up")
DIGEST = "a" * 64


class EMainGuard(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.pilot = self.root / "queue" / "E-02-L20-pilot"
        self.pilot.mkdir(parents=True)
        self.main = self.root / "queue" / "E-02-L20-main"
        self.main.mkdir()
        serialization = {name: {"layer_bytes": 453764480, "descriptor_count": 768}
                         for name in ("q4_0_repair", "mixed_equal")}
        prep = {"encoded_experts": 256, "validated_matrices": 768, "train_token_sha256": [DIGEST] * 12,
                "validation_token_sha256": [DIGEST] * 3, "codec_data_sha256": DIGEST,
                "serialization": serialization}
        for arm in ("shared", "private"):
            prep[arm] = {"repair_tensors": {name: {"sha256": DIGEST} for name in MARKS}}
        self.row = {"stop": "fixed", "input_sha256": DIGEST, "output_token_sha256": DIGEST,
                    "layer": 20, "preparation": prep, "token_match": True, "tokens": 63,
                    "elapsed_s": 13, "wall_s": 13}
        self.plan = {"stage": "main", "mode": "fixed", "package_id": self.main.name, "command": ["fixture"],
                     "required_tokens": 63, "require_match": True, "startup_s": 300, "timeout_s": 180,
                     "series_s": 7200, "planned_tasks": 3, "profile_sha256": DIGEST,
                     "protocol_sha256": DIGEST, "proof_sha256": DIGEST, "e02_layer": 20,
                     "minimum_free_vram_bytes": 14801698816, "minimum_free_host_bytes": 2 ** 31,
                     "preparation_sha256": queue.preparation_sha256(self.row),
                     "tasks": [{"case_id": f"synthetic-{i}", "input_sha256": DIGEST} for i in range(3)]}
        self.rewrite_prior()
        self.free = patch.object(queue.shutil, "disk_usage", return_value=SimpleNamespace(free=2**40))
        self.disk = self.free.start()
        self.addCleanup(self.free.stop)
        self.ram = patch.object(queue, "check_free_host_memory")
        self.addCleanup(self.ram.stop)
        self.memory = self.ram.start()
        self.vram = patch.object(queue, "check_free_vram")
        self.addCleanup(self.vram.stop)
        self.device = self.vram.start()
        replacement = patch.object(queue, "Worker")
        self.addCleanup(replacement.stop)
        self.worker = replacement.start()
        self.child = self.worker.return_value
        self.child.proc.pid = 123
        self.child.request.side_effect = lambda task, limit: dict(self.row, case_id=task["case_id"])

    def rewrite_prior(self, tamper=None):
        receipts = []
        for i in range(3):
            row = copy.deepcopy(self.row)
            if tamper is not None and i == 1:
                tamper(row)
            path = self.pilot / queue.case_name(i)
            queue.atomic(path, {"plan_sha256": DIGEST, "row": row})
            receipts.append(queue.hashed_bytes(path)[1])
        fields = ("mode", "profile_sha256", "protocol_sha256", "timeout_s", "required_tokens", "require_match")
        terminal = self.pilot / "terminal.json"
        queue.atomic(terminal, {**{k: self.plan[k] for k in fields}, "stage": "pilot", "status": "complete",
                                "package_id": self.pilot.name, "plan_sha256": DIGEST, "receipts": receipts})
        self.plan["prior"] = {"terminal": terminal.relative_to(self.root).as_posix(),
                              "sha256": queue.hashed_bytes(terminal)[1]}

    def run_queue(self, deadline=None):
        queue.validate(self.plan)
        return queue.run(self.root, self.main, self.plan, DIGEST, deadline)

    def test_exact_preparation_shared_and_each_source(self):
        self.assertEqual(self.run_queue(), "complete")
        self.assertEqual(self.child.request.call_count, 3)
        self.memory.assert_called_once_with(self.main, 2 ** 31)
        self.device.assert_called_once_with(self.main, 14801698816)

    def test_one_of_three_pilots_has_wrong_repair(self):
        self.rewrite_prior(lambda row: row["preparation"]["private"]["repair_tensors"]["down"].update(sha256="b" * 64))
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()

    def test_stop_after_first_wrong_repair_and_do_not_restart(self):
        bad = copy.deepcopy(self.row)
        bad["preparation"]["shared"]["repair_tensors"]["gate"]["sha256"] = "c" * 64
        self.child.request.side_effect = lambda task, limit: dict(bad, case_id=task["case_id"])
        self.assertEqual(self.run_queue(), "stopped")
        self.assertEqual(self.run_queue(), "stopped")
        self.assertEqual(self.child.request.call_count, 1)

    def test_resume_rechecks_existing_preparation(self):
        row = dict(self.row, case_id=self.plan["tasks"][0]["case_id"], layer=0)
        queue.atomic(self.main / queue.case_name(0), {"plan_sha256": DIGEST, "row": row})
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()

    def test_deadline_is_kept_on_owner_without_worker(self):
        with patch.object(queue.time, "time", return_value=1_000_000):
            self.assertEqual(self.run_queue(1_000_100), "stopped")
        self.worker.assert_not_called()
        record = json.loads((self.main / "owner.json").read_bytes())
        self.assertEqual(record["deadline"], 1_000_100)

    def test_ram_failure_prevents_model_import(self):
        self.memory.side_effect = RuntimeError("synthetic physical RAM refusal")
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()

    def test_vram_failure_prevents_model_import(self):
        self.device.side_effect = RuntimeError("synthetic VRAM refusal")
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()

    def test_disk_reserve_prevents_model_import(self):
        self.disk.return_value = SimpleNamespace(free=queue.FLOOR_BYTES - 1)
        self.assertEqual(self.run_queue(), "stopped")
        self.worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
