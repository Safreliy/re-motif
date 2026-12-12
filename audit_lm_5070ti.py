"""Recalculate the RTX 5070 Ti report from raw run logs with Python stdlib."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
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
    args = parser.parse_args()
    print(json.dumps({"archive": audit_archive(args.archive)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
