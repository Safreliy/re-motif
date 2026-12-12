"""Resume the interrupted second time-budget attempt for seed 46."""

import argparse
import json
from pathlib import Path
import shutil

from run_lm_gpu_budget import FULL_STEPS, ORDER, invoke, write_gate


INITIAL_STEPS = {"motif_small": 7415, "dense": 12288, "motif_untied": 7353}


def read_final(path, model, steps):
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    if (row["event"] != "final" or row["model"] != model or row["seed"] != 46
            or row["regime"] != "time" or row["step"] != steps or not row["schedule_complete"]
            or not path.with_suffix(".pt").is_file() or not path.with_suffix(".log").is_file()):
        raise ValueError(f"unexpected endpoint or missing file: {path}")
    return row


def next_attempt(flags, records):
    order = ORDER[flags.seed]
    distance = {model: abs(row["train_seconds"] - flags.budget)
                for model, (_, row) in records.items()}
    redo = {model for model in order if distance[model] > flags.tolerance}
    if not redo:
        redo = {max(order, key=distance.__getitem__)}
    return {model: min(FULL_STEPS, max(2, round(row["step"] * flags.budget / row["train_seconds"])))
            for model, (_, row) in records.items() if model in redo}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("experiments/gpu_5070ti"))
    flags = parser.parse_args()
    flags.seed, flags.regime, flags.budget, flags.tolerance = 46, "time", 130.0, 2.6
    order = ORDER[46]
    attempts = flags.root / "attempts" / "time" / "s46"
    initial, interrupted = attempts / "a00", attempts / "a01"
    accepted = flags.root / "time"
    if set(attempts.iterdir()) != {initial, interrupted} or list(accepted.glob("*-s46.*")):
        raise ValueError("expected exactly attempts a00/a01 and no accepted s46 files")

    previous_gate = json.loads((initial / "gate.json").read_text(encoding="utf-8"))
    records = {}
    for model in order:
        path = initial / f"{model}-s46.jsonl"
        records[model] = (path, read_final(path, model, INITIAL_STEPS[model]))
    if (previous_gate["accepted"] or previous_gate["budget_seconds"] != flags.budget
            or previous_gate["tolerance_seconds"] != flags.tolerance
            or tuple(previous_gate["training_order"]) != order
            or previous_gate["train_seconds"] != {model: row["train_seconds"] for model, (_, row) in records.items()}):
        raise ValueError("the initial gate does not match a00")

    plan = next_attempt(flags, records)
    prefix = ("motif_small", "dense")
    expected_files = {interrupted / f"{model}-s46{suffix}" for model in prefix for suffix in (".jsonl", ".log", ".pt")}
    if tuple(plan) != order or set(interrupted.iterdir()) != expected_files:
        raise ValueError("expected only the finished shared-8 and dense prefix of a01")
    for model in prefix:
        path = interrupted / f"{model}-s46.jsonl"
        records[model] = (path, read_final(path, model, plan[model]))
        print(f"RECOVERED {path} without repeating training", flush=True)

    current = interrupted
    model = "motif_untied"
    path = current / f"{model}-s46.jsonl"
    print(f"RUN time seed=46 model={model} steps={plan[model]}", flush=True)
    records[model] = (path, invoke(flags, model, path, "run", steps=plan[model]))
    if not write_gate(current / "gate.json", flags, records, list(order)):
        plan = next_attempt(flags, records)
        current = attempts / "a02"
        current.mkdir(exist_ok=False)
        for model in plan:
            path = current / f"{model}-s46.jsonl"
            print(f"RUN time seed=46 model={model} steps={plan[model]}", flush=True)
            records[model] = (path, invoke(flags, model, path, "run", steps=plan[model]))
        if not write_gate(current / "gate.json", flags, records, list(plan)):
            raise SystemExit("Unmatched time seed 46 after a02, test skipped")

    for model in order:
        path, _ = records[model]
        invoke(flags, model, path, "test")
        shutil.copyfile(path, accepted / path.name)
        console = path.with_suffix(".log")
        shutil.copyfile(console, accepted / console.name)
    shutil.copyfile(current / "gate.json", accepted / "gate-s46.json")


if __name__ == "__main__":
    main()
