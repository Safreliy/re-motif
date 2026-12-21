"""Synthetic tests of the production dispatcher, persistence, and worker boundary."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).with_name("queue_runner.py").resolve()
BINDING = "a" * 64
TOKENS = "b" * 64
MOCK = r'''
import json, sys, time
from pathlib import Path
print(json.dumps({"event":"ready","binding_sha256":sys.argv[1]}),flush=True)
for line in sys.stdin:
    row=json.loads(line)
    with Path("dispatch.txt").open("a",encoding="utf-8") as file:
        file.write(row["case_id"]+"\n")
    if row.get("hang"):
        time.sleep(20)
    row.update(stop=row.get("stop","fixed"),tokens=row.get("tokens",64),
               token_match=row.get("token_match",True),elapsed_s=row.get("elapsed_s",0.00001),
               output_token_sha256="b"*64)
    print(json.dumps(row),flush=True)
'''


def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        proof = self.root / "proof.json"
        protocol = self.root / "protocol.json"
        stub = self.root / "worker.py"
        stub.write_text(MOCK, encoding="utf-8")
        self.base = dict(
            stage="short", profile_sha256=BINDING, protocol=protocol.name, proof=proof.name,
            protocol_sha256=write_json(protocol, {}), proof_sha256=write_json(proof, {}),
            command=[sys.executable, "-B", str(stub), BINDING], mode="fixed", require_match=True,
            required_tokens=64, timeout_s=2, startup_s=3, series_s=30, planned_tasks=3,
        )

    def case(self, suffix, **opts):
        return dict(case_id="task" + str(suffix), input_sha256=TOKENS, open=True, **opts)

    def plan(self, package, tasks, **overrides):
        path = self.root / (package + ".json")
        sha = write_json(path, dict(self.base, package_id=package, tasks=tasks, **overrides))
        return path, sha

    def execute(self, manifest, sha):
        args = [sys.executable, "-B", str(RUNNER), "--root", str(self.root),
                "--manifest", manifest.name, "--sha256", sha]
        reply = subprocess.run(args, capture_output=True, text=True, timeout=15)
        local = self.root / "queue" / manifest.stem
        term = json.loads((local / "terminal.json").read_text())
        recorded = (local / "dispatch.txt")
        dispatches = recorded.read_text().splitlines() if recorded.exists() else []
        return reply, term, dispatches

    def test_end_to_end_admission(self):
        short = self.plan("early", [self.case(0, stop="pilot_cap", tokens=3)])
        reply, terminal, dispatches = self.execute(*short)
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (0, "complete", ["task0"]))
        path = self.root / "queue/early/terminal.json"
        prior = dict(terminal=str(path.relative_to(self.root)),
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        pilot = self.plan("pilot", [self.case(n) for n in range(3)], stage="pilot", prior=prior)
        reply, terminal, dispatches = self.execute(*pilot)
        self.assertEqual((reply.returncode, terminal["status"], len(dispatches)), (0, "complete", 3))
        path = self.root / "queue/pilot/terminal.json"
        prior = dict(terminal=str(path.relative_to(self.root)),
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        main = self.plan("main", [self.case(n) for n in range(3)], stage="main", prior=prior)
        reply, terminal, dispatches = self.execute(*main)
        self.assertEqual((reply.returncode, terminal["status"], len(dispatches)), (0, "complete", 3))

    def test_declines_first_slow_result_and_remains_stopped_after_restart(self):
        manifest = self.plan("slow", [self.case(0, stop="pilot_cap", tokens=3, elapsed_s=81)])
        reply, terminal, dispatches = self.execute(*manifest)
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", ["task0"]))
        again, next_terminal, next_dispatches = self.execute(*manifest)
        self.assertEqual((again.returncode, next_terminal, next_dispatches),
                         (1, terminal, dispatches))

    def test_failed_restart_with_unresolved_dispatch(self):
        manifest = self.plan("restart", [self.case(0)])
        package = self.root / "queue/restart"
        package.mkdir(parents=True)
        write_json(package / "pending.json", {"index": 0, "case_id": "task0"})
        reply, terminal, dispatches = self.execute(*manifest)
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", []))
        self.assertIn("Unresolved worker dispatch", terminal["reason"])

    def test_missing_correspondence(self):
        reply, terminal, dispatches = self.execute(*self.plan(
            "unverified", [self.case(0, token_match=False)]
        ))
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", ["task0"]))
        self.assertIn("Token correspondence", terminal["reason"])

    def test_paired_decode_budget_keeps_prefill_fixed(self):
        phase = dict(observed_decode_steps=3, observed_decode_s=0.1,
                     measured_ttft_s=0.45, warmup_s=0.05)
        short = self.case(0, stop="pilot_cap", tokens=4, elapsed_s=0.6, phase_budget=phase)
        matched = self.plan("phase", [short], timeout_s=4, phase_bind="batch_decode_v1")
        reply, terminal, dispatches = self.execute(*matched)
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (0, "complete", ["task0"]))
        stale = self.plan("phase-unbound", [short], timeout_s=4)
        reply, terminal, dispatches = self.execute(*stale)
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", ["task0"]))
        phase["observed_decode_steps"] = 4
        forged = self.plan("phase-invalid", [short], timeout_s=4, phase_bind="batch_decode_v1")
        reply, terminal, _ = self.execute(*forged)
        self.assertEqual((reply.returncode, terminal["reason"]), (1, "Invalid paired phase timings"))

    def test_bounded_is_never_complete_after_timeout(self):
        reply, terminal, dispatches = self.execute(*self.plan(
            "bounded", [self.case(0, stop="timeout", tokens=0)], stage="bounded"
        ))
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", ["task0"]))
        self.assertEqual(terminal["timeouts"], ["task0"])

    def test_watchdog(self):
        reply, terminal, dispatches = self.execute(*self.plan(
            "watchdog", [self.case(0, hang=True)], timeout_s=0.25
        ))
        self.assertEqual((reply.returncode, terminal["status"], dispatches), (1, "stopped", ["task0"]))
        self.assertEqual(len(terminal["receipts"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
