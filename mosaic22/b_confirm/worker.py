"""Fused-only B1 ABBA worker with independent fixed and real-EOS profiles."""
from contextlib import nullcontext, redirect_stdout
import ctypes
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.b_confirm.preflight import verify_case_admission
from mosaic22.c_spec.worker import secure_args
from mosaic22.draft.verify import decode
from mosaic22.model.runtime import bound, load, token_sha
from mosaic22.model.worker import send


ORDERS = (("target", "fused", "fused", "target"), ("fused", "target", "target", "fused"))


class Energy:
    def __init__(self, torch, device):
        self.counter = None
        try:
            import pynvml
            pynvml.nvmlInit()
            idx = torch.cuda._get_nvml_device_index(device)
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.counter = lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
        except (AttributeError, ImportError, OSError, RuntimeError):
            return
        except Exception:
            # NVML may be present while cumulative energy is unsupported.
            return

    def mj(self):
        if self.counter is None:
            return None
        try:
            return self.counter()
        except Exception:
            self.counter = None
            return None


def working_set():
    if sys.platform != "win32":
        return None

    class ProcessMemory(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
            (key, ctypes.c_size_t) for key in ("peak_ws", "ws", "peak_pool_paged", "pool_paged",
                                              "peak_pool_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile")
        ]

    counters = ProcessMemory()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb)
    return {"working_set_bytes": counters.ws, "peak_working_set_bytes": counters.peak_ws} if ok else None


def validate_case(case, protocol):
    stage, mode = case["stage"], case["test_mode"]
    if tuple(case["order"]) != ORDERS[(case["source_ordinal"] - 1) % 2] or stage not in {"short", "pilot", "main"}:
        raise ValueError("Unbound B block order")
    if mode == "fixed":
        rule, = [x for x in protocol["fixed"]["profile"] if x["context"] == len(case["input_ids"])]
        expected = protocol["fixed"]["short_steps"] if stage == "short" else protocol["fixed"]["steps"]
        if stage == "short" and case["source"] != protocol["fixed"]["short_source"]:
            raise ValueError("Wrong baseline drift sentinel")
        if stage in {"short", "pilot"}:
            source, = [s for s in protocol["fixed"]["pilot_sources"] if s["id"] == case["source"]]
            if source["input_sha256"][str(rule["context"])] != case["input_sha256"]:
                raise ValueError("Open B prefix does not match the preregistration")
    elif mode == "real_eos":
        rule = protocol["real_eos"]
        expected = (rule["short_total"] if stage == "short" else rule["cap_total"]) - 1
        if stage == "main" or case["source"] not in rule["source_ids"]:
            raise ValueError("Unbound open EOS case")
        if stage == "short" and case["source"] != rule["short_source"]:
            raise ValueError("Wrong EOS short case")
        if rule["requests_sha256"] != case.get("requests_sha256"):
            raise ValueError("Open EOS request digest differs")
    else:
        raise ValueError("Unsupported B test mode")
    if (case["steps"] != expected or case["arm_timeout_s"] != rule["arm_timeout_s"]
            or case["case_timeout_s"] != rule["case_timeout_s"]
            or case["input_sha256"] != token_sha(case["input_ids"])):
        raise ValueError("B case disagrees with prospective token or timing limits")
    if stage in {"pilot", "main"}:
        required = (protocol["fixed"]["steps"] + 1 if mode == "fixed" else protocol["real_eos"]["cap_total"])
        verify_case_admission(case, required)


def run_case(case, protocol, model, target, bench, torch, matvec, energy, install):
    ids = case["input_ids"]
    steps = case["steps"]
    eos = set(protocol["real_eos"]["eos_ids"]) if case["test_mode"] == "real_eos" else set()
    started = perf_counter()
    warm = []
    observed = []
    expected = None
    status = "fixed"
    mismatch = None
    detail = None
    try:
        # Keep the first measured arm adjacent to its own warmup by warming it last.
        for arm in reversed(case["order"][:2]):
            begin = perf_counter()
            mode = install(model, matvec) if arm == "fused" else nullcontext()
            with mode:
                row = decode(target, ids, protocol["fixed"]["warmup_steps"], eos,
                             timeout_s=case["arm_timeout_s"])
            warm.append({"arm": arm, "wall_s": perf_counter() - begin, "raw_stop": row["stop"]})
            if row["stop"] == "timeout":
                status, detail = "timeout", "warmup"
                break

        if status != "timeout":
            for arm in case["order"]:
                begin = perf_counter()
                torch.cuda.reset_peak_memory_stats()
                telemetry = bench.telemetry()
                ws = working_set()
                energy_before = energy.mj()
                mode = install(model, matvec) if arm == "fused" else nullcontext()
                with mode:
                    row = decode(target, ids, steps, eos, timeout_s=case["arm_timeout_s"])
                energy_after = energy.mj()
                actual = row["output_ids"]
                row.update(arm=arm, wall_s=perf_counter() - begin, telemetry_start=telemetry,
                           telemetry_end=bench.telemetry(), ram_before=ws, ram_after=working_set(),
                           gpu_energy_j=(energy_after - energy_before) / 1000
                           if energy_before is not None and energy_after is not None
                           and energy_after >= energy_before else None,
                           output_token_sha256=token_sha(actual), tokens=len(actual),
                           terminal_eos_id=actual[-1] if row["stop"] == "eos" else None)
                observed.append(row)
                if row["stop"] == "timeout" or row["wall_s"] > case["arm_timeout_s"]:
                    status, detail = "timeout", arm
                    break
                if row["stop"] == "fixed" and len(actual) != steps + 1:
                    status, detail = "systematic_failure", arm
                    break
                if expected is None:
                    expected = row
                elif actual != expected["output_ids"] or row["stop"] != expected["stop"]:
                    position = next((i for i, (a, b) in enumerate(zip(expected["output_ids"], actual))
                                     if a != b), min(len(expected["output_ids"]), len(actual)))
                    status, detail = "mismatch", arm
                    mismatch = {"position": position, "earlier_arm": expected["arm"],
                                "this_arm": arm, "earlier_stops": expected["stop"], "this_stop": row["stop"],
                                "earlier_ids_from_position": expected["output_ids"][position:position+2],
                                "this_ids_from_position": actual[position:position+2]}
                    break
                if perf_counter() - started > case["case_timeout_s"]:
                    status, detail = "timeout", "ABBA case"
                    break
    except torch.cuda.OutOfMemoryError as error:
        status, detail = "oom", str(error)

    elapsed = perf_counter() - started
    complete = status == "fixed" and len(observed) == 4
    if complete:
        raw_stop = observed[0]["stop"]
        if raw_stop == "eos":
            status = "eos"
        elif case["stage"] == "short":
            status = "pilot_cap"
        elif eos:
            status = "token_limit"
    tokens = observed[-1]["tokens"] if observed else 0
    return {"case_id": case["case_id"], "input_sha256": case["input_sha256"], "stage": case["stage"],
            "test_mode": case["test_mode"], "source": case["source"], "context_tokens": len(ids),
            "stop": status, "stop_detail": detail, "observed_arms": observed, "mismatch": mismatch,
            "token_match": complete, "tokens": tokens, "elapsed_s": elapsed,
            "observed_real_eos": complete and status == "eos",
            "output_token_sha256": observed[-1]["output_token_sha256"] if observed else None,
            "phase_budget": {"observed_decode_steps": max(0, tokens - 1),
                             "observed_decode_s": sum(row["decode_s"] for row in observed),
                             "measured_ttft_s": sum(row["ttft_s"] for row in observed),
                             "warmup_s": sum(row["wall_s"] for row in warm)},
            "warmups": warm}


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    protocol = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    all_cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    schedule = {row["case_id"]: row for row in all_cases}
    if not schedule or len(schedule) != len(all_cases):
        raise ValueError("Unbound or duplicate B case")
    for row in all_cases:
        validate_case(row, protocol)
    kernel = protocol["artifacts"]
    bound(args.nvrtc, kernel["nvrtc_sha256"])
    bound(args.nvrtc.with_name("fused_qmv.cu"), kernel["cuda_source_sha256"])

    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.model import fused_experts
        from mosaic22.model.target import J30Target

        bound(Path(fused_experts.__file__), kernel["fused_experts_sha256"])
        setup = perf_counter()
        model, head, _, bench, _, _, _ = load(
            args.inputs, args.xx, args.xix, "shared2001",
            lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(model, head, bench)
        setup_s = perf_counter() - setup
        module_spec = importlib.util.spec_from_file_location("mosaic22_nvrtc_qmv", args.nvrtc)
        nvrtc = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(nvrtc)
        setup = perf_counter()
        matvec = nvrtc.FusedMatvec()
        jit_s = perf_counter() - setup
        energy = Energy(torch, target.device)
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in all_cases],
          "setup": {"assembly_s": setup_s, "jit_s": jit_s}})
    for line in sys.stdin:
        incoming = json.loads(line)
        case = schedule[incoming["case_id"]]
        if incoming["input_sha256"] != case["input_sha256"]:
            raise ValueError("B request/input binding disagrees")
        with torch.inference_mode(), redirect_stdout(sys.stderr):
            row = run_case(case, protocol, model, target, bench, torch, matvec, energy, fused_experts.install)
        row.update(assembly_s=setup_s, jit_s=jit_s)
        send(row)
        if not row["token_match"]:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
