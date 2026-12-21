"""One bounded NDJSON GPU case for the frozen A-FP8-L0-01 profile."""
import argparse
from contextlib import redirect_stdout
import ctypes
import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, rooted, token_sha
from mosaic22.model.worker import send


def host_memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64)
            for key in ("total_physical", "available_physical", "total_page", "available_page",
                        "total_virtual", "available_virtual", "extended_virtual")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("Cannot verify physical host memory on the expected Windows operator")
    return {"host_available_physical_bytes": status.available_physical,
            "host_total_physical_bytes": status.total_physical}


def open_prompts(source_dir, definition):
    prompts = []
    for source in definition["sources"]:
        path = rooted(source_dir, source["id"] + ".json")
        payload = json.loads(bound(path, source["file_sha256"]).read_bytes())
        if payload["id"] != source["id"] or payload["domain"] != source["domain"]:
            raise ValueError("Unexpected audited source")
        ids = payload["ids"][:definition["tokens_per_input"]]
        digest = token_sha(ids)
        if len(ids) != definition["tokens_per_input"] or digest != source["token_sha256_64"]:
            raise ValueError("Teacher-forced prefix digest differs")
        prompts.append(ids)
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "binding", "probe-lock", "source-dir", "case"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("binding-sha256", "probe-lock-sha256", "case-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--xix", type=Path, default="E:/MosaicXIX")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve(strict=True))
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")

    expected_caches = ("TEMP", "TMP", "HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")
    owned = [args.binding, args.probe_lock, args.source_dir, args.case, Path.cwd().resolve()]
    owned += [Path(os.environ[name]).resolve() for name in expected_caches]
    if (args.xix == args.root or any(not p.is_relative_to(args.root) for p in owned)
            or not sys.flags.isolated or not sys.dont_write_bytecode
            or any(os.environ.get(name) != "1" for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        raise ValueError("Isolated offline XXII environment required")
    bound(args.binding, args.binding_sha256)
    definition = json.loads(bound(args.probe_lock, args.probe_lock_sha256).read_bytes())
    case = json.loads(bound(args.case, args.case_sha256).read_bytes())
    prompts = open_prompts(args.source_dir, definition)
    flat = [token for row in prompts for token in row]
    input_sha = token_sha(flat)
    if input_sha != case["input_sha256"] or len(prompts) != 4 or definition["layer"] != 0:
        raise ValueError("Invalid bounded A-FP8 input census")

    model_dir = rooted(args.xix, "model")
    for filename, key in (("config.json", "model_config_sha256"),
                          ("model.safetensors.index.json", "model_index_sha256"),
                          ("tokenizer.json", "tokenizer_sha256")):
        bound(rooted(model_dir, filename), definition[key])
    sys.path.insert(0, str(args.xix))
    with redirect_stdout(sys.stderr):
        import torch
        from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
        from mosaic19 import model19
        from mosaic22.a_fp8.probe import LayerTiming, run

        if Path(model19.__file__).resolve() != rooted(args.xix, "mosaic19/model19/__init__.py"):
            raise ValueError("Unexpected source checkpoint loader")
        bound(Path(hf.__file__), definition["model_runtime_sha256"])
    send({"event": "ready", "binding_sha256": args.binding_sha256,
          "cases": [{"case_id": case["case_id"], "input_sha256": input_sha}]})
    request = json.loads(sys.stdin.readline())
    if (request["case_id"], request["input_sha256"]) != (case["case_id"], input_sha):
        raise ValueError("Unbound A-FP8 request")
    limit = definition["admission"]["case_timeout_seconds"]
    timing = LayerTiming(limit)
    start = perf_counter()
    status, count = "fixed", len(flat)
    try:
        with redirect_stdout(sys.stderr):
            initial_host = host_memory()
            if initial_host["host_available_physical_bytes"] < definition["memory_budget"]["prelaunch_min_free_host_bytes"]:
                raise MemoryError("A-FP8-01 physical host admission floor not met")
            data = run(model_dir, prompts, hf, definition, timing)
            data.update(host_before=initial_host, host_after=host_memory())
        if not data["numerical_pass"]:
            status = "numerical_mismatch"
        data["measurement_status"] = "passed" if data["numerical_pass"] else "numerical_refusal"
    except TimeoutError:
        status, count = "timeout", 0
        data = {**timing.summary(), "timeout_phase": timing.phase}
    except (MemoryError, torch.cuda.OutOfMemoryError) as error:
        status, count = "oom", 0
        data = {**timing.summary(), "error_phase": timing.phase, "reason": str(error)}
    send({**data, "case_id": case["case_id"], "input_sha256": input_sha,
          "input_token_match": True, "stop": status,
          "tokens": count, "elapsed_s": perf_counter() - start,
          "profile": "one_l0_teacher_forced_no_logits", "input_token_sha256": [token_sha(p) for p in prompts]})


if __name__ == "__main__":
    main()
