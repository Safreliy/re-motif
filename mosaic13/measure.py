"""Score and profile the fixed main matrix. Record each invocation, including failures."""
import argparse
import gc
import json
import runpy
import sys
import time
import traceback
from pathlib import Path

import torch


def tasks(jobs, test):
    yield ["verify_runs", "matrix.json"] + (["--test"] if test else [])
    for seed in (17, 29, 43):
        runs = ["runs/" + name for name, cfg in jobs.items() if cfg["seed"] == seed]
        yield ["bench", "--runs", *runs, "--out", f"runs/bench_{seed}.jsonl"]
    for kind in ("shared", "evo", "evo_random"):
        root = f"runs/{kind}_17"
        yield ["diagnose", "--ckpt", root + "/last.pt", "--data", "data",
               "--out", root + "/diagnose.json"]
    for kind in ("hier", "flat"):
        root = f"runs/{kind}_17"
        yield ["probe_hierarchy", "--ckpt", root + "/last.pt", "--data", "data",
               "--docs", "8", "--out", root + "/probe_hierarchy.json"]
    yield ["probe_evolution", "--data", "data", "--runs",
           *["runs/" + name for name in jobs if name.startswith("evo_")]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    jobs = json.loads(Path("matrix.json").read_text())["jobs"]
    assert len(jobs) == 27
    for name in jobs:
        log = Path("runs", name, "metrics.jsonl")
        assert json.loads(log.read_text().splitlines()[-1])["event"] == "end"
    history = Path("runs/measurement.jsonl")
    completed = set()
    if history.exists():
        for line in history.read_text().splitlines():
            row = json.loads(line)
            if row["ok"]:
                completed.add(tuple(row["command"]))
    failures = []
    for cmd in tasks(jobs, args.test):
        if tuple(cmd) in completed:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        record = dict(command=cmd, start=time.time())
        original = sys.argv
        try:
            sys.argv = list(cmd)
            runpy.run_module(cmd[0], run_name="__main__")
            torch.cuda.synchronize()
            record["ok"] = True
        except (Exception, SystemExit):
            failures.append(cmd[0])
            record.update(ok=False, error=traceback.format_exc())
            traceback.print_exc()
        finally:
            sys.argv = original
            record.update(end=time.time(), peak=torch.cuda.max_memory_allocated())
            print(record, flush=True)
            with history.open("a", encoding="utf8") as f:
                print(json.dumps(record), file=f)
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
