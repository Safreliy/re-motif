"""One sealed, bounded crop-isolation case on the operator's CUDA host."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.a_fp8.worker import host_memory
from mosaic22.c_spec.worker import secure_args
from mosaic22.model import runtime
from mosaic22.model.worker import send


def main():
    args = secure_args()
    runtime.bound(args.binding, args.binding_sha256)
    definition = json.loads(runtime.bound(args.dev, args.dev_sha256).read_bytes())
    case, = json.loads(runtime.bound(args.cases, args.cases_sha256).read_bytes())
    ids = case["input_ids"]
    if (len(ids) != definition["input"]["prefix_tokens"]
            or runtime.token_sha(ids) != case["input_sha256"]
            or case["input_sha256"] != definition["input"]["input_sha256"]):
        raise ValueError("Unexpected crop-isolation source token binding")
    expected = definition["runtime_sha256"]
    runtime.bound(Path(runtime.__file__), expected["runtime.py"])
    with redirect_stdout(sys.stderr):
        import torch
        from transformers import cache_utils
        from mosaic22.c_spec.crop_isolation import diagnose
        from mosaic22.model.target import J30Target

        runtime.bound(Path(cache_utils.__file__), expected["cache_utils.py"])
        model, head, _, bench, *_ = runtime.load(
            args.inputs, args.xx, args.xix, "shared2001",
            lambda event, **info: send({"event": event, **info})
        )
        runtime.bound(Path(bench.hf.__file__), expected["modeling_qwen4_moe.py"])
        target = J30Target(model, head, bench)
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": case["case_id"], "input_sha256": case["input_sha256"]}]})
    request = json.loads(sys.stdin.readline())
    if (request["case_id"], request["input_sha256"]) != (case["case_id"], case["input_sha256"]):
        raise ValueError("Unbound crop-isolation request")
    usage = host_memory()
    if usage["host_available_physical_bytes"] < definition["resource_envelope"]["host_free_min_bytes"]:
        raise MemoryError("Insufficient physical memory for the independent retained-state controls")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    progress = {"phase": "before_first_forward", "completed_scenarios": []}
    try:
        with redirect_stdout(sys.stderr):
            report = diagnose(target, ids, definition, progress)
        stop = "fixed"
    except TimeoutError:
        report = {"diagnostic_ids": [], **progress}
        stop = "timeout"
    send({**report, **usage, "case_id": case["case_id"], "input_sha256": case["input_sha256"],
          "elapsed_s": perf_counter() - start, "stop": stop, "tokens": len(report["diagnostic_ids"]),
          "token_match": report.get("crop_isolation_pass", False),
          "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
          "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
          "diagnostic_only": True, "eos_tested": False})


if __name__ == "__main__":
    main()
