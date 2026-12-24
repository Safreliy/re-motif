"""Run C's local FP32 calibration and emit metrics without document identifiers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(args, result, elapsed, peak_rss):
    log = [json.loads(line) for line in args.log.read_bytes().splitlines() if line]
    meta, final = log[0], log[-1]
    cal = next(row for row in reversed(log) if "tokens" in row)
    if (result["code_sha256"] != args.evaluator_sha256 or result["precision"] != "fp32"
            or result["device"] != "cpu" or result["freeze_sha256"] is not None
            or result["weight_sha256"] != final["sha256"]
            or result["split_sha256"] != meta["cal_sha"]):
        raise ValueError("Local score does not match the frozen cal inputs")
    if result["producer_precision"] != "bf16" or len(result["docs"]) != args.docs:
        raise ValueError("Unexpected producer precision or cal document count")

    baseline = cal["docs"][:args.docs]
    fp32 = []
    if args.gpu_fp32:
        reference = json.loads(args.gpu_fp32.read_bytes())
        if (reference["weights"] != final["sha256"] or reference["cal_sha"] != meta["cal_sha"]
                or reference["precision"] != "fp32"):
            raise ValueError("GPU FP32 reference has different weights, data or precision")
        fp32 = reference["base"][:args.docs]

    rows = []
    for index, (doc, bf16) in enumerate(zip(result["docs"], baseline, strict=True)):
        row = {"targets": doc["bytes"], "cpu_fp32_nll": doc["nll_sum"] / doc["bytes"],
               "gpu_bf16_nll": bf16}
        if index < len(fp32):
            row["gpu_fp32_nll"] = fp32[index]
        rows.append(row)
    targets = sum(row["targets"] for row in rows)
    return {"checkpoint_sha256": final["sha256"], "evaluator_sha256": args.evaluator_sha256,
            "cal_sha256": meta["cal_sha"], "cpu_torch": result["torch_version"],
            "cpu_threads": 2, "wall_s": elapsed, "peak_rss_kib": peak_rss,
            "targets": targets, "rows": rows,
            "cpu_fp32_nll": sum(x["nll_sum"] for x in result["docs"]) / targets,
            "gpu_bf16_nll": sum(x["targets"] * x["gpu_bf16_nll"] for x in rows) / targets,
            "projected_cal64_wall_s": elapsed * 64 / len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("cal", type=Path)
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--evaluator-sha256", required=True)
    parser.add_argument("--docs", type=int, choices=range(1, 65), default=4,
                        metavar="1..64")
    parser.add_argument("--gpu-fp32", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.cal.name != "cal.bin" or digest(args.evaluator) != args.evaluator_sha256:
        raise ValueError("Use the producer cal.bin and the verified C evaluator")

    command = [sys.executable, "-B", str(args.evaluator), str(args.weights), str(args.log),
               str(args.cal), "--device", "cpu", "--precision", "fp32", "--docs", str(args.docs),
               "--score-only"]
    threads = {key: "2" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    start = time.monotonic()
    completed = subprocess.run(command, env={**os.environ, **threads}, capture_output=True,
                               check=True, timeout=900)
    elapsed = time.monotonic() - start
    result = compare(args, json.loads(completed.stdout), elapsed,
                     resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    with args.out.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
