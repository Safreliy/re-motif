"""Analyze the frozen Level I endpoint from a CSV of per-episode query metrics."""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from statistics import fmean, quantiles


STEPS = (0, 1, 5, 10, 20)
LOG_STEPS = tuple(math.log1p(step) for step in STEPS)


def load_curves(path, methods, variance_floor):
    curves = defaultdict(dict)
    variances = {}
    with open(path, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            method = row["method"]
            if method not in methods:
                continue
            key = tuple(row[column] for column in ("seed", "program", "placement", "episode"))
            if not all(key):
                raise ValueError("Pairing IDs must be nonempty")
            step = int(row["step"])
            if step not in STEPS:
                raise ValueError(f"Unexpected adaptation step: {step}")
            mse = float(row["query_mse"])
            variance = float(row["calibration_variance"])
            if not all(math.isfinite(value) and value >= 0 for value in (mse, variance)):
                raise ValueError(f"Invalid metric for {key}")
            if variances.setdefault(key, variance) != variance:
                raise ValueError(f"Calibration variance differs within paired episode {key}")
            curve = curves[method, key]
            if step in curve:
                raise ValueError(f"Duplicate observation for {method}, {key}, step {step}")
            curve[step] = mse / max(variance, variance_floor)
    return curves


def auc(curve):
    if set(curve) != set(STEPS):
        raise ValueError(f"Incomplete adaptation curve with steps {sorted(curve)}")
    return sum(
        (curve[left] + curve[right]) * (x_right - x_left) / 2
        for left, right, x_left, x_right in zip(STEPS, STEPS[1:], LOG_STEPS, LOG_STEPS[1:])
    ) / LOG_STEPS[-1]


def effect(pairs):
    if pairs:
        open_mean, control_mean = map(fmean, zip(*pairs))
    else:
        raise ValueError("No paired observations")
    if control_mean <= 0:
        raise ValueError("Relative improvement is undefined at zero comparator AUC")
    difference = control_mean - open_mean
    return {
        "open_auc": open_mean,
        "control_auc": control_mean,
        "difference": difference,
        "relative_improvement": difference / control_mean,
    }


def analyze(curves, open_method, control, draws, bootstrap_seed):
    open_keys = {key for method, key in curves if method == open_method}
    control_keys = {key for method, key in curves if method == control}
    if not open_keys or open_keys != control_keys:
        raise ValueError("Methods must have identical, nonempty episode keys")
    grouped = defaultdict(list)
    design_by_seed = defaultdict(set)
    for key in sorted(open_keys):
        seed, program, placement, episode = key
        grouped[seed, program].append((auc(curves[open_method, key]), auc(curves[control, key])))
        design_by_seed[seed].add((program, placement, episode))
    seeds = sorted(design_by_seed)
    design = design_by_seed[seeds[0]]
    if any(seed_design != design for seed_design in design_by_seed.values()):
        raise ValueError("Crossed bootstrap requires the same episode design in each seed")
    programs = sorted({program for program, _, _ in design})
    cells = {key: tuple(map(fmean, zip(*pairs))) for key, pairs in grouped.items()}

    def comparisons(sampled_seeds, sampled_programs):
        return effect([cells[seed, program] for seed in sampled_seeds for program in sampled_programs])

    summary = comparisons(seeds, programs)
    summary["per_seed"] = {seed: comparisons([seed], programs) for seed in seeds}
    summary["leave_one_seed_out"] = {
        omitted: comparisons([seed for seed in seeds if seed != omitted], programs)
        for omitted in seeds
        if len(seeds) > 1
    }
    summary.update(
        seeds=len(seeds),
        programs=len(programs),
        paired_episodes=len(open_keys),
        bootstrap_draws=draws,
        bootstrap_seed=bootstrap_seed,
        preliminary=len(seeds) < 5,
        uncertainty_scope="Crossed seed and program clusters, conditional on fixed placements",
    )
    if len(seeds) > 1 and len(programs) > 1:
        rng = random.Random(bootstrap_seed)
        boot = [
            comparisons(rng.choices(seeds, k=len(seeds)), rng.choices(programs, k=len(programs)))
            for _ in range(draws)
        ]
        for metric in ("difference", "relative_improvement"):
            percentiles = quantiles([draw[metric] for draw in boot], n=1000, method="inclusive")
            summary[f"{metric}_95pct_interval"] = [percentiles[24], percentiles[974]]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Frozen primary cell only, support 32")
    parser.add_argument("--open-method", required=True)
    parser.add_argument("--control", required=True)
    parser.add_argument("--variance-floor", type=float, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=913)
    args = parser.parse_args()
    if args.open_method == args.control:
        parser.error("Choose distinct method IDs")
    if not math.isfinite(args.variance_floor) or args.variance_floor <= 0:
        parser.error("Variance floor must be finite and positive")
    if args.draws < 2:
        parser.error("At least two bootstrap draws are required")
    curves = load_curves(args.csv, (args.open_method, args.control), args.variance_floor)
    summary = analyze(curves, args.open_method, args.control, args.draws, args.bootstrap_seed)
    summary.update(open_method=args.open_method, control=args.control, variance_floor=args.variance_floor)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
