"""Run the approved CPU FP32 test matrix locally, retaining private raw receipts."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

from mosaic26.e.local_cal import digest


def build_inventory(runs, args):
    wanted = {row["weight_sha256"] for row in runs}
    weights = {}
    for cache in args.weight_cache:
        for receipt in sorted(cache.rglob("download.json")):
            value = json.loads(receipt.read_bytes())
            sha = value["checkpoint_sha256"]
            if sha in wanted and sha not in weights:
                checkpoint, = receipt.parent.glob("*.pt")
                if checkpoint.stat().st_size == value["bytes"] and digest(checkpoint) == sha:
                    weights[sha] = checkpoint
    inventory = {}
    for row in runs:
        job = row["job_id"]
        checkpoint = weights.get(row["weight_sha256"])
        if checkpoint is None:
            raise ValueError(f"Missing verified local checkpoint: {job}")
        matches = [path for path in (args.handoffs / job).glob("*.jsonl")
                   if digest(path) == row["log_sha256"]]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous local training log: {job}")
        inventory[job] = {key: os.path.relpath(path, args.inventory.parent)
                          for key, path in (("weights", checkpoint), ("log", matches[0]))}
    with args.inventory.open("x", encoding="utf-8") as stream:
        print(json.dumps(inventory, indent=2), file=stream)
    return inventory


def bind(args):
    if digest(args.freeze) != args.freeze_sha256:
        raise ValueError("Freeze SHA differs from the approved receipt")
    plan = json.loads(args.freeze.read_bytes())
    if (plan["protocol"] != "mosaic26-equal-byte-freeze-r1"
            or plan["test_execution"] != "cpu_fp32"):
        raise ValueError("The freeze must explicitly authorize CPU FP32")
    for key, path in (("evaluator", args.evaluator), ("statistics", args.statistics)):
        if digest(path) != plan["artifacts"][key]["sha256"]:
            raise ValueError(f"Frozen {key} SHA mismatch")
    selected = {(candidate, seed) for candidate, seeds in plan["test_candidate_seeds"].items()
                for seed in seeds}
    rows = [run for run in plan["runs"] if (run["candidate"], run["seed"]) in selected]
    if not selected or len(rows) != len(selected) or {(x["candidate"], x["seed"]) for x in rows} != selected:
        raise ValueError("The freeze does not bind all and only the requested candidate starts")
    if any(type(row.get("target_steps")) is not int or row["target_steps"] < 1 for row in rows):
        raise ValueError("Every frozen start must declare its trained horizon")
    jobs = {row["job_id"] for row in rows}
    if len(jobs) != len(rows) or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]+", job) for job in jobs):
        raise ValueError("Invalid or repeated frozen job ID")
    if args.weight_cache and not args.inventory.exists():
        inventory = build_inventory(rows, args)
    else:
        inventory = json.loads(args.inventory.read_bytes())
    if set(inventory) != jobs:
        raise ValueError("Local inventory must contain exactly the frozen jobs")
    for row in rows:
        job = row["job_id"]
        local = inventory[job]
        for path_key, sha_key in (("weights", "weight_sha256"), ("log", "log_sha256")):
            path = (args.inventory.parent / local[path_key]).resolve(strict=True)
            if digest(path) != row[sha_key]:
                raise ValueError(f"Local {path_key} does not match the freeze: {job}")
            local[path_key] = str(path)
    return plan, rows, inventory


def run_private(command, stdout, stderr):
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    start = time.monotonic()
    with stdout.open("wb") as out, stderr.open("ab") as err:
        subprocess.run(command, env=environment, stdout=out, stderr=err, check=True, timeout=1200)
    return time.monotonic() - start


def check_score(path, args, row, test):
    result = json.loads(path.read_bytes())
    if (result["freeze_sha256"] != args.freeze_sha256 or result["device"] != "cpu"
            or result["precision"] != "fp32" or result["candidate"] != row["candidate"]
            or result["seed"] != row["seed"] or result["step"] != row["target_steps"]
            or result["weight_sha256"] != row["weight_sha256"]
            or result["log_sha256"] != row["log_sha256"] or result["split_sha256"] != test["sha256"]
            or len(result["docs"]) != test["documents"]):
        raise ValueError(f"Unexpected frozen evaluator receipt: {row['job_id']}")


def score(args, plan, runs, inventory):
    test = plan["data"]["test"]
    if (args.corpus.stat().st_size != test["bytes"]
            or digest(args.corpus.with_suffix(".json")) != test["manifest_sha256"]
            or digest(args.corpus) != test["sha256"]):
        raise ValueError("Locally reproduced test files differ from the freeze")
    output_files = []
    for row in runs:
        job = row["job_id"]
        path = args.private / f"eval-{job}.json"
        receipt_path = path.with_suffix(".receipt.json")
        output_files.append(path)
        if path.is_file():
            check_score(path, args, row, test)
            previous = json.loads(receipt_path.read_bytes())
            if previous["evaluation_sha256"] != digest(path):
                raise ValueError(f"Cached evaluator output differs from its receipt: {job}")
            continue
        command = [sys.executable, "-B", str(args.evaluator), inventory[job]["weights"],
                   inventory[job]["log"], str(args.corpus), "--device", "cpu", "--precision", "fp32",
                   "--docs", str(test["documents"]), "--score-only", "--candidate", row["candidate"],
                   "--freeze", str(args.freeze), "--freeze-sha", args.freeze_sha256]
        temporary = path.with_suffix(".part")
        elapsed = run_private(command, temporary, path.with_suffix(".stderr"))
        check_score(temporary, args, row, test)
        measurement = {"job_id": job, "seconds": elapsed, "evaluation_sha256": digest(temporary),
                       "max_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
        receipt_path.write_text(json.dumps(measurement, indent=2) + "\n")
        temporary.rename(path)
        with (args.private / "progress.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(measurement), file=stream)
    summary = args.private / "paired-summary.json"
    temporary = summary.with_suffix(".part")
    run_private([sys.executable, "-B", str(args.statistics), str(args.freeze),
                 str(args.corpus.with_suffix(".json")), *map(str, output_files)],
                temporary, summary.with_suffix(".stderr"))
    paired = json.loads(temporary.read_bytes())
    if paired["freeze_sha256"] != args.freeze_sha256 or paired["test_execution"] != "cpu_fp32":
        raise ValueError("Unexpected paired statistics receipt")
    temporary.replace(summary)
    return len(output_files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("inventory", type=Path, help="Local job IDs mapped to weights and log paths")
    parser.add_argument("evaluator", type=Path)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--corpus", type=Path, help="Omit for a readiness check without reading any test data")
    parser.add_argument("--weight-cache", action="append", type=Path, default=[],
                        help="Verified local checkpoint directory to index if INVENTORY is absent")
    parser.add_argument("--handoffs", type=Path, help="Verified training logs for a new local inventory")
    args = parser.parse_args()
    if bool(args.weight_cache) != bool(args.handoffs):
        parser.error("Specify both --weight-cache and --handoffs to build a missing inventory")
    plan, runs, inventory = bind(args)
    if args.corpus is None:
        print(json.dumps({"freeze_sha256": args.freeze_sha256, "ready_checkpoints": len(runs)}))
        return

    os.umask(0o077)
    args.private.mkdir(parents=True, exist_ok=True)
    if args.private.stat().st_mode & 0o077:
        raise ValueError("The evaluation directory must be private")
    with (args.private / "suite.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = score(args, plan, runs, inventory)
    print(json.dumps({"freeze_sha256": args.freeze_sha256, "completed_checkpoints": count}))


if __name__ == "__main__":
    main()
