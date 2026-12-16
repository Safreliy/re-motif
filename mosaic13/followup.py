"""Run transfer, paired adaptive controls and dev-only extensions in sequence."""
import argparse
import gc
import hashlib
import json
import os
import runpy
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from adaptive import controls
from runner import execute


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def adaptive_plan(root, stop):
    jobs, links = {}, {}
    for seed in (17, 29, 43):
        name = f"ad_{seed}"
        replay, fixed = controls(lines(root / name / "metrics.jsonl"))
        mask = replay["evolution"]["replay"]
        k = fixed["model"]["blocks"]
        ref = {6: f"k6_{seed}", 8: f"shared_{seed}"}.get(k)
        if not ref:
            ref = f"ad_fixed_{seed}"
            jobs[ref] = fixed
        replay_name = f"ad_replay_{seed}" if any(mask) else name
        if any(mask):
            jobs[replay_name] = replay
        links[name] = dict(mask=mask, final_blocks=k, replay=replay_name, fixed=ref)
    return dict(jobs=jobs, comparisons=links, stop=stop, reserve_s=90)


def extension(path, stop):
    plan = json.loads(path.read_text(encoding="utf8"))
    if plan["stop"] != stop:
        raise RuntimeError(f"Stop mismatch in {path}")
    record = dict(pid=os.getpid(), start=time.time(), plan=path.name,
                  stop=stop, jobs=len(plan["jobs"]),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps(record), flush=True)
    with Path("runs/stages.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(record), file=f)
    execute(plan)


def measure(cmd):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    record = dict(command=cmd, start=time.time(), ok=False)
    original = sys.argv
    try:
        sys.argv = list(cmd)
        runpy.run_module(cmd[0], run_name="__main__")
        torch.cuda.synchronize()
        record["ok"] = True
    except (Exception, SystemExit):
        record["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        sys.argv = original
        record.update(end=time.time(), peak=torch.cuda.max_memory_allocated())
        with Path("runs/measurement.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(record), file=f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", required=True)
    parser.add_argument("stages", nargs="+", choices=["nearby", "retrieval", "adaptive",
                                                      "repeats", "longer", "scale"])
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.stop).timestamp()
    if abs(deadline - float(os.environ["MOSAIC_STOP"])) > .01:
        raise RuntimeError("Run followup through watch13 with matching --stop")
    for stage in args.stages:
        if time.time()+90 >= deadline:
            break
        print("stage", stage, time.time(), flush=True)
        if stage == "nearby":
            root = Path("runs/nearby_17")
            if not (root / "diagnose.json").exists():
                measure(["diagnose", "--ckpt", str(root/"last.pt"), "--data", "data",
                         "--out", str(root/"diagnose.json")])
        elif stage == "retrieval":
            import retrieval_series
            try:
                retrieval_series.run()
            except Exception:
                traceback.print_exc()
        elif stage == "adaptive":
            path = Path("runs/adaptive_plan.json")
            path.write_text(json.dumps(adaptive_plan(Path("runs"), args.stop), indent=2))
            extension(path, args.stop)
        else:
            extension(Path(stage + ".json"), args.stop)


if __name__ == "__main__":
    main()
