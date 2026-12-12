"""Recalculate the RTX 5070 Ti report from raw run logs with Python stdlib."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
from datetime import datetime
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VARIANTS = ("dense", "motif_small", "motif_untied")
ARCHIVE_VARIANTS = ("dense", "motif", "motif_small")
SEEDS = (42, 43, 44, 45, 46)
STEPS_PER_PASS = 12_288
TARGETS_PER_STEP = 8_192
VAL_TARGETS = 1_144_247
TEST_TARGETS = 1_287_655
PARAMETERS = {
    "dense": 6_693_376, "motif": 6_699_520,
    "motif_small": 6_498_304, "motif_untied": 7_504_384,
}
RUN_ORDER = {
    42: ("dense", "motif_small", "motif_untied"),
    43: ("motif_small", "motif_untied", "dense"),
    44: ("motif_untied", "dense", "motif_small"),
    45: ("dense", "motif_untied", "motif_small"),
    46: ("motif_small", "dense", "motif_untied"),
}
# Two-sided 95% Student quantiles for df=1..4 (up to five paired seeds).
T_CRITICAL = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
CONTRASTS = (("motif_small", "dense"), ("motif_small", "motif_untied"),
             ("motif_untied", "dense"))
DATA = {
    "train": (100_663_297, "15d17cf86059f28c31d6fcd044a68450be642a24c0d82f2839c3ede93e8c2e45"),
    "val": (1_144_248, "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"),
    "test": (1_287_656, "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, label, *, absolute=1e-10, relative=1e-12):
    require(math.isclose(actual, expected, abs_tol=absolute, rel_tol=relative),
            f"{label}: {actual!r} != {expected!r}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def bpb(metric, targets):
    require(metric["tokens"] == targets, f"expected {targets} evaluation targets")
    score = metric["nats"] / math.log(2)
    require(math.isfinite(score) and score > 0, f"invalid BPB: {score}")
    check_close(metric["bpb"], score, "recorded BPB")
    return score


def model_means(rows):
    counts = {row["parameters"] for row in rows}
    require(len(counts) == 1, f"inconsistent parameter count: {counts}")
    result = {"n": len(rows), "parameters": counts.pop()}
    for metric in ("test_bpb", "val_bpb", "seconds", "targets", "bytes_per_second", "peak_vram"):
        result[metric] = statistics.fmean(row[metric] for row in rows)
    result["test_sd"] = statistics.stdev(row["test_bpb"] for row in rows) if len(rows) > 1 else None
    return result


def paired_deltas(by_seed, pairs=CONTRASTS):
    results = {}
    for a, b in pairs:
        deltas = {
            seed: rows[a]["test_bpb"] - rows[b]["test_bpb"]
            for seed, rows in by_seed.items() if a in rows and b in rows
        }
        n = len(deltas)
        mean = statistics.fmean(deltas.values()) if n else None
        sd = statistics.stdev(deltas.values()) if n > 1 else None
        margin = T_CRITICAL[n - 1] * sd / math.sqrt(n) if sd is not None else None
        results[f"{a}-{b}"] = {
            "n": n, "deltas": deltas, "mean": mean, "sd": sd,
            "ci95": [mean - margin, mean + margin] if margin is not None else None,
        }
    return results


def lr_at(step, steps, warmup):
    if step <= warmup:
        return 0.001 * step / warmup
    fraction = (step - warmup) / (steps - warmup)
    return 0.0001 + 0.00045 * (1 + math.cos(math.pi * fraction))


def timing_violations(rows, budget):
    tolerance = budget * 0.02
    violations = [
        f"{variant}: {row['seconds']:.6f} s beyond tolerance {tolerance:.2f} s"
        for variant, row in rows.items() if abs(row["seconds"] - budget) > tolerance
    ]
    seconds = [row["seconds"] for row in rows.values()]
    spread = max(seconds) - min(seconds)
    if spread > tolerance:
        violations.append(f"spread: {spread:.6f} s beyond tolerance {tolerance:.2f} s")
    return violations


def audit_run(path, regime):
    events = read_jsonl(path)
    config = events[0]
    model, seed = config["model"], config["seed"]
    require(config["event"] == "config" and model in VARIANTS and seed in SEEDS,
            f"{path}: invalid config identity")
    clocks = [datetime.fromisoformat(row["utc"]) for row in events]
    require(clocks == sorted(clocks), f"{path}: UTC timestamps go backwards")
    for row in events:
        require((row["model"], row["seed"], row["regime"], row["run_id"]) ==
                (model, seed, regime, config["run_id"]), f"{path}: run identity changed")
    settings = dict(context=256, batch=32, targets_per_step=TARGETS_PER_STEP,
                    parameters=PARAMETERS[model], precision="bf16 autocast", framework="eager",
                    optimizer="fused AdamW", betas=[0.9, 0.95], weight_decay=0.1,
                    grad_clip=1.0, peak_lr=0.001, terminal_lr=0.0001)
    for key, value in settings.items():
        require(config[key] == value, f"{path}: unexpected {key}: {config[key]}")
    require("RTX 5070 Ti" in config["device"], f"{path}: unexpected GPU")
    splits = ("train",) if regime == "calibration" else ("train", "val")
    for split in splits:
        stream = config["corpus"][split]
        require((stream["bytes"], stream["sha256"]) == DATA[split], f"{path}: {split} digest/size")
    steps, warm = config["steps_planned"], config["warmup_steps"]
    require(0 < warm < steps <= STEPS_PER_PASS and warm == round(0.075 * steps),
            f"{path}: invalid schedule horizon")
    require(config["budget_targets"] == steps * TARGETS_PER_STEP, f"{path}: planned targets")
    require(regime != "bytes" or steps == STEPS_PER_PASS, f"{path}: byte budget")
    require(regime != "calibration" or (seed, steps) == (42, 600), f"{path}: calibration plan")

    blocks, trajectory, startup, final, test = [], [], None, None, None
    previous = 0
    elapsed = 0.0
    for row in events[1:]:
        kind = row["event"]
        if kind == "startup":
            require(startup is None and not blocks and row["warmup_steps"] == 120
                    and row["warmup_seconds"] > 0 and row["compile_seconds"] == 0,
                    f"{path}: invalid disposable startup")
            startup = row
            continue
        require(startup is not None, f"{path}: missing startup")
        require(kind == "test" if final else kind in {"train", "val", "final"},
                f"{path}: unexpected event {kind}")
        step = row["step"]
        require(0 < step <= steps and row["targets"] == step * TARGETS_PER_STEP,
                f"{path}: invalid step or target count")
        if kind == "train":
            period = 200 if regime == "calibration" else 100
            require(step == min(previous + period, steps) and row["block_steps"] == step - previous
                    and row["block_seconds"] > 0, f"{path}: inconsistent training block")
            elapsed += row["block_seconds"]
            previous = step
            blocks.append(row["block_seconds"] / row["block_steps"])
            check_close(row["bpb"], row["train_nats"] / math.log(2), f"{path}: train BPB")
            check_close(row["bytes_per_second"], row["targets"] / elapsed, f"{path}: throughput")
        require(step == previous, f"{path}: event detached from its training step")
        check_close(row["train_seconds"], elapsed, f"{path}: accumulated time")
        if kind != "test":
            check_close(row["lr"], lr_at(step, steps, warm), f"{path}: LR at {step}")
        if kind == "val":
            require(regime != "calibration" and row["eval_seconds"] > 0, f"{path}: validation")
            score = bpb(dict(tokens=row["val_targets"], nats=row["nats"], bpb=row["bpb"]), VAL_TARGETS)
            trajectory.append({"step": step, "seconds": elapsed, "targets": row["targets"],
                               "bpb": score, "eval_seconds": row["eval_seconds"]})
        elif kind == "final":
            require(step == steps and row["schedule_complete"] and row["warmup_steps"] == warm,
                    f"{path}: incomplete schedule")
            require(row["parameters"] == PARAMETERS[model]
                    and 0 < row["peak_vram_bytes"] <= row["peak_reserved_bytes"],
                    f"{path}: invalid final model stats")
            check_close(row["bytes_per_second"], row["targets"] / elapsed, f"{path}: final throughput")
            check_close(row["warmup_seconds"], startup["warmup_seconds"], f"{path}: startup timing")
            check_close(row["compile_seconds"], startup["compile_seconds"], f"{path}: compilation timing")
            check_close(row["eval_seconds"], sum(point["eval_seconds"] for point in trajectory),
                        f"{path}: validation timing sum")
            if regime == "calibration":
                require(len(blocks) == 3 and row["val_bpb"] is None, f"{path}: calibration val")
            else:
                expected = sorted(set(range(500, steps + 1, 500)) | {steps})
                require([point["step"] for point in trajectory] == expected, f"{path}: validation steps")
                check_close(row["val_bpb"], trajectory[-1]["bpb"], f"{path}: final validation BPB")
            final = row
        elif kind == "test":
            require(test is None and regime != "calibration" and row["eval_seconds"] > 0
                    and row["verified_test_sha256"] == DATA["test"][1], f"{path}: invalid test")
            test = row
    result = {"path": str(path), "model": model, "seed": seed, "started": config["utc"],
              "order_sha256": config["order_sha256"], "source_hashes": config["sources"],
              "budget": config["budget_seconds"], "tolerance": config["tolerance_seconds"],
              "steps_planned": steps, "finished": final["utc"] if final else None,
              "validation_history": trajectory, "test_at": test["utc"] if test else None}
    if final:
        result.update(seconds=elapsed, steps=steps, targets=final["targets"],
                      parameters=PARAMETERS[model], peak_vram=final["peak_vram_bytes"],
                      bytes_per_second=final["targets"] / elapsed, val_bpb=final["val_bpb"],
                      compile_seconds=final["compile_seconds"], startup_seconds=final["warmup_seconds"],
                      eval_seconds=final["eval_seconds"], terminal_lr=final["lr"], warmup_steps=warm)
        if regime == "calibration":
            result.update(seconds_per_step=statistics.median(blocks), calibrated_blocks=blocks)
    if test:
        result["test_bpb"] = bpb(dict(tokens=test["test_targets"], nats=test["test_nats"],
                                      bpb=test["test_bpb"]), TEST_TARGETS)
        result["test_eval_seconds"] = test["eval_seconds"]
    return result


def audit_calibration(root):
    rows = {row["model"]: row for path in sorted(root.glob("*.jsonl"))
            if (row := audit_run(path, "calibration"))["finished"]}
    if set(rows) != set(VARIANTS):
        return {"runs": rows, "budget": None}
    budget = round(STEPS_PER_PASS * rows["dense"]["seconds_per_step"])
    planned = {variant: min(STEPS_PER_PASS, round(budget / row["seconds_per_step"]))
               for variant, row in rows.items()}
    return {"runs": rows, "budget": budget, "tolerance": 0.02 * budget, "planned_steps": planned}


def audit_regime(root, regime, calibration):
    attempts = sorted((audit_run(path, regime) for path in root.rglob("*.jsonl")),
                      key=lambda row: row["started"])
    seeds, decision = {}, {}
    for seed in SEEDS:
        group = [row for row in attempts if row["seed"] == seed]
        first_models = tuple(dict.fromkeys(row["model"] for row in group))
        require(len({row["order_sha256"] for row in group}) <= 1, f"seed {seed}: different data order")
        tested = [row for row in group if row["test_at"]]
        if regime == "bytes":
            require(len({row["model"] for row in tested}) == len(tested), f"seed {seed}: duplicate test")
            seeds[seed] = {row["model"]: row for row in tested}
            continue
        if not group:
            decision[seed] = {"state": "unstarted"}
            continue
        require(first_models == RUN_ORDER[seed][:len(first_models)], f"seed {seed}: order {first_models}")
        budget = calibration["budget"]
        require(budget is not None, f"seed {seed}: time run without calibration")
        variants = {name: [row for row in group if row["model"] == name] for name in VARIANTS}
        for model, runs in variants.items():
            expected = calibration["planned_steps"][model]
            for row in runs:
                require(row["budget"] == budget, f"{row['path']}: deviating time budget")
                check_close(row["tolerance"], calibration["tolerance"], f"{row['path']}: tolerance")
                require(row["steps_planned"] == expected, f"{row['path']}: expected {expected} steps")
                if row["finished"]:
                    expected = min(STEPS_PER_PASS, round(row["steps"] * budget / row["seconds"]))

        completed = [[row for row in variants[model] if row["finished"]] for model in VARIANTS]
        combinations = [dict(zip(VARIANTS, rows, strict=True)) for rows in product(*completed)]
        choices = [rows for rows in combinations if not timing_violations(rows, budget)]
        selected = min(choices, key=lambda rows: max(row["finished"] for row in rows.values())) if choices else {}
        require(all(row is selected.get(row["model"]) for row in tested),
                f"seed {seed}: test outside the first time-matched triple")
        if tested:
            require(min(row["test_at"] for row in tested) >= max(row["finished"] for row in selected.values()),
                    f"seed {seed}: test before the timing gate")
        if len(tested) == len(VARIANTS):
            seeds[seed] = selected
            decision[seed] = {"state": "accepted", "spread": max(row["seconds"] for row in tested)
                              - min(row["seconds"] for row in tested)}
        else:
            last = combinations[-1] if combinations else {}
            decision[seed] = {"state": "incomplete", "tests": len(tested),
                              "last_timing_violations": timing_violations(last, budget) if last else []}
    means = {}
    for model in VARIANTS:
        rows = [group[model] for group in seeds.values() if model in group]
        if rows:
            means[model] = model_means(rows)
    return {"seeds": seeds, "means": means, "attempts": attempts, "decision": decision,
            "contrasts": paired_deltas(seeds)}


def interpolate_archive(trajectory, seconds):
    left = None
    for point in trajectory:
        if point["seconds"] == seconds:
            return point["bpb"]
        if point["seconds"] > seconds:
            require(left is not None, "archive interpolation would extrapolate left")
            span = point["seconds"] - left["seconds"]
            weight = (seconds - left["seconds"]) / span
            return (1 - weight) * left["bpb"] + weight * point["bpb"]
        left = point
    raise ValueError("archive interpolation would extrapolate right")


def audit_archive(root):
    seeds = {}
    mask = gzip.decompress((root / "wt103_test.bin.gz").read_bytes())
    require(len(mask) == TEST_TARGETS + 1 and set(mask) == {0, 1}, "archive test mask format")
    mask_targets = sum(mask[1:])
    require(mask_targets == 7_496, "archive test mask target count")
    mask_digest = hashlib.sha256(mask).hexdigest()
    for seed in SEEDS[:3]:
        base = root / f"seed{seed}"
        rows = seeds[seed] = {}
        for variant in ARCHIVE_VARIANTS:
            history = read_jsonl(base / f"{variant}.jsonl")
            result = read_json(base / f"{variant}.json")
            final = result["final"]
            require(history[-1] == final, f"{seed}/{variant}: archive footer mismatch")
            require(final["step"] == STEPS_PER_PASS, "archive final step mismatch")
            require(final["tokens"] == STEPS_PER_PASS * TARGETS_PER_STEP, "archive target mismatch")
            require(result["model"]["parameters"] == PARAMETERS[variant], "archive parameter mismatch")
            check_close(final["lr"], 0.0001, "archive final LR")
            rows[variant] = {
                "parameters": result["model"]["parameters"], "steps": final["step"],
                "targets": final["tokens"], "seconds": final["seconds"],
                "peak_vram": result["peak_allocated_bytes"],
                "bytes_per_second": final["tokens"] / final["seconds"],
                "test_bpb": bpb(result["test"], TEST_TARGETS),
                "val_bpb": bpb(final["val"], VAL_TARGETS),
                "val_history": [
                    {"seconds": row["seconds"], "targets": row["tokens"],
                     "bpb": bpb(row["val"], VAL_TARGETS)}
                    for row in history if "val" in row
                ],
            }
        for row in rows.values():
            row["interpolated_val_bpb"] = interpolate_archive(
                row.pop("val_history"), rows["dense"]["seconds"]
            )
        if seed in (43, 44):
            overlap = read_json(base / "overlap.json")
            require(overlap["mask_sha256"] == mask_digest, "archive test mask hash")
            for variant, metrics in overlap["models"].items():
                kept = metrics["kept_targets"]
                excluded = metrics["excluded_targets"]
                require(kept + excluded == TEST_TARGETS and excluded == mask_targets,
                        "archive masked evaluation target count")
                combined = (kept * metrics["kept_bpb"] + excluded * metrics["excluded_bpb"]) / TEST_TARGETS
                check_close(combined, metrics["full_bpb"], "archive recombined full BPB")
                check_close(combined, rows[variant]["test_bpb"], "archive original test BPB", absolute=1e-8)
                rows[variant]["masked_test_bpb"] = metrics["kept_bpb"]
    summary = {}
    for variant in ARCHIVE_VARIANTS:
        rows = [models[variant] for models in seeds.values()]
        summary[variant] = model_means(rows)
        summary[variant]["interpolated_val_bpb"] = statistics.fmean(
            row["interpolated_val_bpb"] for row in rows
        )
    summary["shared8_time_ratio"] = summary["motif_small"]["seconds"] / summary["dense"]["seconds"]
    return {"seeds": seeds, "means": summary, "test_mask_sha256": mask_digest,
            "test_mask_targets": mask_targets,
            "contrasts": paired_deltas(seeds, (("motif_small", "dense"), ("motif", "dense")))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/lm_large")
    parser.add_argument("--runs", type=Path, default=ROOT / "experiments/gpu_5070ti")
    args = parser.parse_args()
    calibration = audit_calibration(args.runs / "calibration")
    result = {"archive": audit_archive(args.archive), "calibration": calibration}
    for regime in ("time", "bytes"):
        result[regime] = audit_regime(args.runs / regime, regime, calibration)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
