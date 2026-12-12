"""Run one preregistered seed sequentially and gate held-out evaluation."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ORDER = {
    42: ("dense", "motif_small", "motif_untied"),
    43: ("motif_small", "motif_untied", "dense"),
    44: ("motif_untied", "dense", "motif_small"),
    45: ("dense", "motif_untied", "motif_small"),
    46: ("motif_small", "dense", "motif_untied"),
}
FULL_STEPS = 12288
TRAINER = Path(__file__).with_name("train_lm_gpu_budget.py")


def invoke(flags, model, path, mode, *, steps=None):
    arguments = [
        sys.executable, "-u", str(TRAINER), mode, "--regime", flags.regime,
        "--model", model, "--seed", str(flags.seed), "--data", str(flags.data),
        "--log", str(path),
    ]
    if steps is not None:
        arguments.extend(("--steps", str(steps)))
    if flags.regime == "time":
        arguments.extend(("--budget-seconds", str(flags.budget),
                          "--tolerance-seconds", str(flags.tolerance)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".log").open("ab") as log:
        result = subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"{mode} failed with code {result.returncode}, see {path.with_suffix('.log')}")
    endpoint = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
    expected = "final" if mode == "run" else "test"
    if endpoint["event"] != expected:
        raise SystemExit(f"{path}: expected final event {expected}")
    print(path, json.dumps(endpoint), flush=True)
    return endpoint


def write_gate(path, flags, records, committed):
    times = [row["train_seconds"] for _, row in records.values()]
    allowed = flags.regime == "bytes" or (
        all(abs(seconds - flags.budget) <= flags.tolerance for seconds in times)
        and max(times) - min(times) <= flags.tolerance)
    details = dict(seed=flags.seed, regime=flags.regime, budget_seconds=flags.budget,
                   tolerance_seconds=flags.tolerance, accepted=allowed,
                   training_order=committed, run_paths={
                       model: item.relative_to(flags.root).as_posix()
                       for model, (item, _) in records.items()},
                   train_seconds=dict(zip(records, times)), spread_seconds=max(times) - min(times))
    path.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(path, json.dumps(details), flush=True)
    return allowed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("time", "bytes"), required=True)
    parser.add_argument("--seed", choices=tuple(ORDER), type=int, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("experiments/gpu_5070ti"))
    parser.add_argument("--budget", type=float)
    parser.add_argument("--tolerance", type=float)
    parser.add_argument("--steps-dense", type=int)
    parser.add_argument("--steps-motif-small", type=int)
    parser.add_argument("--steps-motif-untied", type=int)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--resume-first-attempt", action="store_true",
                        help="Reuse a completed prefix of the first training round before its gate")
    flags = parser.parse_args()
    if flags.attempts < 1:
        parser.error("--attempts must be positive")
    order = ORDER[flags.seed]
    if flags.regime == "bytes":
        steps = dict.fromkeys(order, FULL_STEPS)
    else:
        steps = {model: getattr(flags, f"steps_{model}") for model in order}
        if not (flags.budget and flags.budget > 0 and flags.tolerance and flags.tolerance > 0):
            parser.error("time regime requires positive --budget and --tolerance")
        if not all(value is not None and 2 <= value <= FULL_STEPS for value in steps.values()):
            parser.error(f"time steps must be in [2, {FULL_STEPS}] for all variants")

    attempts = flags.root / "attempts" / flags.regime / f"s{flags.seed}"
    recovered = {}
    if flags.resume_first_attempt:
        first = attempts / "a00"
        if not attempts.is_dir() or list(attempts.iterdir()) != [first] or not first.is_dir():
            parser.error("resume requires exactly one existing attempt directory a00")
        prefix = []
        for model in order:
            path = first / f"{model}-s{flags.seed}.jsonl"
            if not path.is_file():
                break
            rows = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(rows[-1])
            if (row["event"] != "final" or row["seed"] != flags.seed or row["model"] != model
                    or row["regime"] != flags.regime or row["step"] != steps[model]
                    or not row["schedule_complete"] or not path.with_suffix(".pt").is_file()):
                parser.error(f"cannot resume from {path}: missing a matching completed endpoint")
            prefix.extend(path.with_suffix(suffix) for suffix in (".jsonl", ".log", ".pt"))
            recovered[model] = row
        if not recovered or set(first.iterdir()) != set(prefix):
            parser.error("resume requires only the journal, console and checkpoint of each completed run")
    else:
        attempts.mkdir(parents=True, exist_ok=False)
    accepted = flags.root / flags.regime
    accepted.mkdir(parents=True, exist_ok=True)
    records = {}
    for attempt in range(flags.attempts):
        current = attempts / f"a{attempt:02}"
        current.mkdir(exist_ok=attempt == 0 and flags.resume_first_attempt)
        executed = []
        for model in order:
            if attempt and model not in redo:
                continue
            path = current / f"{model}-s{flags.seed}.jsonl"
            if attempt == 0 and model in recovered:
                records[model] = (path, recovered[model])
                executed.append(model)
                print(f"RECOVERED {path} without repeating training", flush=True)
                continue
            print(f"RUN {flags.regime} seed={flags.seed} model={model} steps={steps[model]}", flush=True)
            records[model] = (path, invoke(flags, model, path, "run", steps=steps[model]))
            executed.append(model)
        if write_gate(current / "gate.json", flags, records, executed):
            break
        # Rerun out-of-window endpoints. If all are within the individual
        # window, rerun the furthest endpoint until the paired spread fits.
        distance = {model: abs(row["train_seconds"] - flags.budget)
                    for model, (_, row) in records.items()}
        redo = {model for model in distance if distance[model] > flags.tolerance}
        if not redo:
            redo = {max(order, key=distance.__getitem__)}
        for model in redo:
            row = records[model][1]
            estimate = round(row["step"] * flags.budget / row["train_seconds"])
            steps[model] = min(FULL_STEPS, max(2, estimate))
    else:
        raise SystemExit(f"Unmatched {flags.regime} seed {flags.seed}, test skipped")

    for model in order:
        path, _ = records[model]
        invoke(flags, model, path, "test")
        shutil.copyfile(path, accepted / path.name)
        console = path.with_suffix(".log")
        shutil.copyfile(console, accepted / console.name)
    shutil.copyfile(current / "gate.json", accepted / f"gate-s{flags.seed}.json")


if __name__ == "__main__":
    main()
