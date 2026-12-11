"""Check the long-run logs and compare validation BPB at matched training time."""
import argparse
from bisect import bisect_left
import json
from math import cos, exp, isclose, isfinite, log, pi
from pathlib import Path
from statistics import mean, stdev

MODELS = ("dense", "motif", "motif_small")
STEPS = 12288
BATCH_TOKENS = 8192


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def interpolate(points, seconds):
    """Interpolate only between actual timed validation observations."""
    times = [row["seconds"] for row in points]
    if not times or not times[0] <= seconds <= times[-1]:
        raise ValueError("timing comparison would require extrapolation")
    idx = bisect_left(times, seconds)
    right = points[idx]
    left = right if times[idx] == seconds else points[idx - 1]
    weight = 0 if left is right else (seconds - left["seconds"]) / (right["seconds"] - left["seconds"])
    return dict(seconds=seconds, step_bounds=[left["step"], right["step"]],
                time_bounds=[left["seconds"], right["seconds"]],
                lr_bounds=[left["lr"], right["lr"]], right_weight=weight,
                val_bpb=(1 - weight) * left["val"]["bpb"] + weight * right["val"]["bpb"])


def check_metrics(row, size):
    require(row["tokens"] == size - 1, "incorrect evaluation sample size")
    ce = row["nats"]
    require(isfinite(ce) and ce > 0 and isclose(row["bpb"], ce / log(2))
            and isclose(row["perplexity"], exp(ce)), "inconsistent evaluation metrics")


def read_model(folder, name, manifest):
    result = read(folder / f"{name}.json")
    history = [json.loads(line) for line in (folder / f"{name}.jsonl").read_bytes().splitlines()]
    cfg = manifest["config"]
    sizes = manifest["corpus"]["splits"]
    require(result["model"]["variant"] == name and history[-1] == result["final"], "summary mismatch")
    require([r["step"] for r in history] == [20, *range(100, STEPS, 100), STEPS], "missing log")
    previous = 0
    for row in history:
        step = row["step"]
        require(row["tokens"] == step * BATCH_TOKENS and isfinite(row["train_nats"]), "bad train log")
        require(previous < row["seconds"] and isclose(row["tokens_per_second"] * row["seconds"],
                                                     row["tokens"]), "invalid timing")
        previous = row["seconds"]
        warm = cfg["warmup"]
        factor = step / warm if step <= warm else 0.55 + 0.45 * cos(pi * (step - warm) / (STEPS - warm))
        require(isclose(row["lr"], cfg["peak_lr"] * factor), "learning rate schedule mismatch")
        require(("val" in row) == (step % 500 == 0 or step == STEPS), "validation schedule mismatch")
        if "val" in row:
            check_metrics(row["val"], sizes["val"]["tokens"])
    check_metrics(result["test"], sizes["test"]["tokens"])
    return result, [r for r in history if "val" in r]


def compare(folder):
    manifest = read(folder / "manifest.json")
    cfg = manifest["config"]
    require(sorted(cfg["variants"]) == sorted(MODELS), "expected all three models")
    require(cfg["batch"] * cfg["context"] == BATCH_TOKENS and cfg["epochs"] == 1, "wrong batch or epoch")
    require(manifest["corpus"]["splits"]["train"]["tokens"] == STEPS * BATCH_TOKENS + 1, "wrong corpus size")
    models = {key: read_model(folder, key, manifest) for key in MODELS}
    seconds = min(result["final"]["seconds"] for result, _ in models.values())
    rows = {}
    for key, (result, points) in models.items():
        rows[key] = dict(parameters=result["model"]["parameters"],
                         train_seconds=result["final"]["seconds"],
                         val_bpb=result["final"]["val"]["bpb"],
                         test_bpb=result["test"]["bpb"], test_ppl=result["test"]["perplexity"],
                         matched_time=interpolate(points, seconds))
    return rows


def summarize(root, seeds):
    runs = {str(seed): compare(root / f"seed{seed}") for seed in seeds}
    summary = {}
    for key in MODELS:
        rows = [run[key] for run in runs.values()]
        values = [r["test_bpb"] for r in rows]
        summary[key] = dict(parameters=rows[0]["parameters"], test_bpb=mean(values),
                            test_bpb_sd=stdev(values) if len(rows) > 1 else None,
                            val_bpb=mean(r["val_bpb"] for r in rows),
                            matched_val_bpb=mean(r["matched_time"]["val_bpb"] for r in rows),
                            train_seconds=mean(r["train_seconds"] for r in rows),
                            test_ppl=mean(r["test_ppl"] for r in rows))
    return dict(summary=summary, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/lm_large"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.seeds), indent=2))
