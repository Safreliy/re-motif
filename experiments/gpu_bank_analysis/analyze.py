"""Recompute GPU regression metrics and draw paired learning curves."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_run(path):
    records = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        records[row["kind"]].append(row)

    metadata, = records["run"]
    resources, = records["resources"]
    cuda, = records["cuda"]
    train = records["train"]
    evaluations = records["eval"]
    args = metadata["args"]
    epochs = args["epochs"]
    splits = metadata["dataset"]["splits"]
    if not str(args["device"]).startswith("cuda") or not cuda["total_memory_bytes"]:
        raise ValueError(f"{path}: expected CUDA run")
    if [row["epoch"] for row in evaluations] != list(range(epochs + 1)):
        raise ValueError(f"{path}: missing or unordered evaluation checkpoints")
    if not train:
        raise ValueError(f"{path}: missing training history")

    curve = []
    for checkpoint in evaluations:
        pieces = list(checkpoint["by_task_sse_and_rows"].values())
        rows = sum(count for _, count in pieces)
        sse = math.fsum(value for value, _ in pieces)
        if rows != checkpoint["rows"] or rows != splits["eval"]["examples"]:
            raise ValueError(f"{path}: inconsistent evaluation counts")
        mse = sse / rows
        if not math.isclose(mse, checkpoint["mse"], rel_tol=1e-6, abs_tol=1e-10):
            raise ValueError(f"{path}: reported MSE differs from task aggregates")
        curve.append({
            "epoch": checkpoint["epoch"], "updates": checkpoint["updates"],
            "rows": rows, "sse": sse, "mse": mse,
        })

    return {
        "log": path.name, "seed": args["seed"], "args": args,
        "bank_entries": metadata["bank_entries"],
        "parameters": metadata["trainable_parameters"],
        "topology_sha256": metadata["topology_sha256"], "splits": splits,
        "cuda_name": cuda["name"], "gpu_memory_bytes": cuda["total_memory_bytes"],
        "train_seconds": resources["train_seconds"],
        "peak_allocated_bytes": resources["peak_allocated_bytes"],
        "peak_reserved_bytes": resources["peak_reserved_bytes"],
        "train": train, "curve": curve,
        "task_rows": {
            task: value[1]
            for task, value in evaluations[-1]["by_task_sse_and_rows"].items()
        },
    }


def verify_pairs(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run["seed"]].append(run)
    for seed, group in groups.items():
        first = group[0]
        for run in group[1:]:
            for key in ("splits", "cuda_name", "gpu_memory_bytes", "task_rows"):
                if run[key] != first[key]:
                    raise ValueError(f"seed {seed}: {key} mismatch in {run['log']}")
            for key in ("epochs", "batch_size", "learning_rate", "max_updates"):
                if run["args"].get(key) != first["args"].get(key):
                    raise ValueError(f"seed {seed}: training {key} mismatch in {run['log']}")
            if [p["updates"] for p in run["curve"]] != [p["updates"] for p in first["curve"]]:
                raise ValueError(f"seed {seed}: update count mismatch in {run['log']}")
    return groups


def write_outputs(runs, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "recomputed.json").write_text(json.dumps(runs, indent=2) + "\n")
    fields = ["seed", "log", "bank_entries", "parameters", "train_seconds",
              "peak_allocated_bytes", "peak_reserved_bytes", "initial_mse", "final_mse"]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            row = {key: run[key] for key in fields[:-2]}
            writer.writerow(row | {
                "initial_mse": run["curve"][0]["mse"],
                "final_mse": run["curve"][-1]["mse"],
            })


def plot(groups, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(groups), 2, figsize=(10, 3.5 * len(groups)), squeeze=False)
    for (seed, runs), (left, right) in zip(sorted(groups.items()), axes):
        for run in runs:
            curve = run["curve"]
            name = Path(run["log"]).stem
            line, = left.plot(
                [point["updates"] for point in curve], [point["mse"] for point in curve],
                marker="o", label=name,
            )
            train = run["train"]
            right.plot([point["updates"] for point in train], [point["mse"] for point in train],
                       color=line.get_color(), marker=".")
        left.set_title(f"Held-out evaluation · seed {seed}")
        right.set_title(f"Training · seed {seed}")
        left.legend(fontsize=8)
        for ax in (left, right):
            ax.set_xlabel("Optimizer updates")
            ax.set_ylabel("MSE")
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    runs = [read_run(path) for path in args.logs]
    groups = verify_pairs(runs)
    write_outputs(runs, args.output)
    if args.plot:
        plot(groups, args.output)


if __name__ == "__main__":
    main()
