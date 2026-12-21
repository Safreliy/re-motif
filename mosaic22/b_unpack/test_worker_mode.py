"""Regression for the execution mode of the B-02 warmups and both measured arms."""
from contextlib import ExitStack, contextmanager
import io
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mosaic22.b_confirm import worker as timing_worker
from mosaic22.b_unpack import unpack, worker
from mosaic22.model import target


class WorkerModeTest(unittest.TestCase):
    def test_entire_pair_uses_inference_mode_in_fixed_and_real_eos(self):
        for mode, order in (
            ("fixed", timing_worker.ORDERS[0]),
            ("real_eos", timing_worker.ORDERS[1]),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                self.check_pair(Path(temporary), mode, order)

    def check_pair(self, directory, mode, order):
        case = {
            "case_id": "B-02-synthetic", "input_sha256": "synthetic", "input_ids": [1, 2],
            "stage": "short", "test_mode": mode, "source": "synthetic", "order": order,
            "steps": 2, "arm_timeout_s": 85, "case_timeout_s": 420,
        }
        definition = {"id": "B-02-EXACT-UNPACK"}
        micro_row = {"stop": "fixed", "numerical_pass": True, "candidate": definition["id"],
                     "input_sha256": "test-lock", "kernel_sha256": worker.KERNEL_SHA}
        for name, value in (("binding", {}), ("dev", definition), ("cases", [case]),
                            ("checkpoint", {"row": micro_row})):
            (directory / name).write_text(json.dumps(value), encoding="utf-8")
        args = SimpleNamespace(
            binding=directory / "binding", binding_sha256="test",
            dev=directory / "dev", dev_sha256="test-lock",
            cases=directory / "cases", cases_sha256="test",
            checkpoint=directory / "checkpoint", checkpoint_sha256="test",
            inputs=directory, xx=directory, xix=directory,
        )
        request = io.StringIO(json.dumps({key: case[key] for key in ("case_id", "input_sha256")}) + "\n")
        bench = SimpleNamespace(telemetry=lambda: {})
        visits, messages = [], []
        active = "target"

        @contextmanager
        def install(_kernel, _definition):
            nonlocal active
            active = "fused"
            try:
                yield
            finally:
                active = "target"

        def decode(_target, _ids, steps, eos, *, timeout_s):
            visits.append((active, torch.is_inference_mode_enabled(), torch.is_grad_enabled(),
                           torch.ones(1).is_inference()))
            ids = [42, next(iter(eos))] if eos else list(range(steps + 1))
            return {"output_ids": ids, "stop": "eos" if eos else "fixed", "decode_s": 0.001, "ttft_s": 0.001}

        pack = ModuleType("mosaic22.profile")
        pack.__path__ = []
        pack.nvrtc_qmv = ModuleType("mosaic22.profile.nvrtc_qmv")
        pack.nvrtc_qmv.__file__ = str(directory / "nvrtc_qmv.py")
        kernel = SimpleNamespace(close=lambda: self.assertFalse(torch.is_inference_mode_enabled()))
        with torch.inference_mode(False), torch.enable_grad(), ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", {"mosaic22.profile": pack,
                                                          "mosaic22.profile.nvrtc_qmv": pack.nvrtc_qmv}))
            for module, name, replacement in (
                (worker, "secure_args", lambda: args),
                (worker, "bound", lambda path, _digest: path),
                (worker, "load", lambda *_args: (None, None, None, bench)),
                (worker, "send", messages.append),
                (worker, "Energy", lambda *_args: SimpleNamespace(mj=lambda: None)),
                (worker, "validate_case", lambda *_args: None),
                (worker.sys, "stdin", request),
                (target, "J30Target", lambda *_args: SimpleNamespace(device="cpu")),
                (unpack, "frozen_modules", lambda *_args: None),
                (unpack, "make_kernel", lambda *_args: kernel),
                (unpack, "install", install),
                (torch.cuda, "reset_peak_memory_stats", lambda: None),
                (timing_worker, "decode", decode),
            ):
                stack.enter_context(patch.object(module, name, replacement))
            worker.main()
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())
        expected = [*reversed(order[:2]), *order]
        self.assertEqual(visits, [(arm, True, False, True) for arm in expected])
        self.assertTrue(messages[-1]["token_match"])
        self.assertEqual(messages[-1]["stop"], "eos" if mode == "real_eos" else "pilot_cap")


if __name__ == "__main__":
    unittest.main()
