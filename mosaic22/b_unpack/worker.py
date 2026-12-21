"""Use the exact unpack candidate for a bounded microprobe or a sealed B1 pair."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.b_confirm.worker import Energy, run_case, validate_case
from mosaic22.c_spec.worker import secure_args
from mosaic22.model.runtime import bound, load
from mosaic22.model.worker import send


NVRTC_SHA = "ab79c5beb2c6a171d574c437d9e796903a9a788c1d5372d97b0579b8cebfbc48"
KERNEL_SHA = "7321ab96e27b03b1b1fc2aac4523f7d87b8e980ee5012f23ddae8ed247527ecd"
B_TIMING_SHA = "2c4c4a421bbf759d8a257d2180fd6407e5f1d0bbbcc8a674eabd67c2fa1f8ec4"


def main():
    args = secure_args()
    bound(args.binding, args.binding_sha256)
    definition = json.loads(bound(args.dev, args.dev_sha256).read_bytes())
    all_cases = json.loads(bound(args.cases, args.cases_sha256).read_bytes())
    schedule = {row["case_id"]: row for row in all_cases}
    if not schedule or len(schedule) != len(all_cases) or definition["id"] != "B-02-EXACT-UNPACK":
        raise ValueError("Unbound B-02 schedule")
    micro = len(all_cases) == 1 and all_cases[0].get("kind") == "unpack_micro"
    if micro:
        if all_cases[0]["input_sha256"] != args.dev_sha256:
            raise ValueError("Microprobe fixture is not tied to its protocol")
    else:
        baseline = Path(__file__).parents[1] / "b_confirm/protocol.json"
        timing = json.loads(bound(baseline, B_TIMING_SHA).read_bytes())
        micro_receipt = json.loads(bound(args.checkpoint, args.checkpoint_sha256).read_bytes())["row"]
        if (micro_receipt["stop"] != "fixed" or not micro_receipt["numerical_pass"]
                or micro_receipt["candidate"] != definition["id"]
                or micro_receipt["input_sha256"] != args.dev_sha256 or micro_receipt["kernel_sha256"] != KERNEL_SHA):
            raise ValueError("B-02 failed its prerequisite byte-equality test")
        for case in all_cases:
            if case["stage"] not in {"short", "pilot"} or not case["case_id"].startswith("B-02-"):
                raise ValueError("B-02 measurements require a distinct open experiment")
            validate_case(case, timing)
    with redirect_stdout(sys.stderr):
        import torch
        from mosaic22.b_unpack.micro import probe
        from mosaic22.b_unpack.unpack import frozen_modules, install, make_kernel
        from mosaic22.model.target import J30Target
        from mosaic22.profile import nvrtc_qmv

        bound(Path(nvrtc_qmv.__file__), NVRTC_SHA)
        model, head, _, bench, *_ = load(
            args.inputs, args.xx, args.xix, "shared2001", lambda event, **info: send({"event": event, **info})
        )
        target = J30Target(model, head, bench)
        frozen_modules(definition)
        jit_begin = perf_counter()
        kernel = make_kernel(KERNEL_SHA)
        jit = perf_counter() - jit_begin
        energy = Energy(torch, target.device)
    send({"event": "ready", "binding_sha256": args.binding_sha256, "jit_s": jit,
          "cases": [{"case_id": c["case_id"], "input_sha256": c["input_sha256"]} for c in all_cases]})
    try:
        for line in sys.stdin:
            request = json.loads(line)
            case = schedule[request["case_id"]]
            if request["input_sha256"] != case["input_sha256"]:
                raise ValueError("B-02 input digest changed")
            with torch.inference_mode(), redirect_stdout(sys.stderr):
                if micro:
                    started = perf_counter()
                    torch.cuda.reset_peak_memory_stats()
                    report = probe(target, kernel, definition)
                    row = {**report, "case_id": case["case_id"], "input_sha256": case["input_sha256"],
                           "numerical_pass": report["passed"], "stop": "fixed" if report["passed"] else "numerical_mismatch",
                           "tokens": 1, "elapsed_s": perf_counter() - started,
                           "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
                else:
                    row = run_case(case, timing, model, target, bench, torch, kernel, energy,
                                   lambda _model, unpack: install(unpack, definition))
            send({**row, "candidate": definition["id"], "kernel_sha256": KERNEL_SHA, "jit_s": jit})
    finally:
        kernel.close()


if __name__ == "__main__":
    main()
