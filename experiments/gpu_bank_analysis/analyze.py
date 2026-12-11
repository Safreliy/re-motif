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
    if [row["epoch"] for row in train] != list(range(1, epochs + 1)):
        raise ValueError(f"{path}: missing or unordered training checkpoints")
    train_rows = splits["sft"]["examples"]
    tasks = metadata["dataset"]["teacher_tasks"]
    batch_size = args["batch_size"]
    batches_per_epoch = tasks * math.ceil((train_rows // tasks) / batch_size)
    for row, checkpoint in zip(train, evaluations[1:]):
        expected_updates = row["epoch"] * batches_per_epoch
        if args["max_updates"]:
            expected_updates = min(expected_updates, args["max_updates"])
        if row["updates"] != expected_updates or checkpoint["updates"] != expected_updates:
            raise ValueError(f"{path}: incomplete or inconsistent optimization budget")
        if not args["max_updates"] and row["rows"] != train_rows:
            raise ValueError(f"{path}: incomplete training epoch")

    bank_entries = metadata["bank_entries"]
    bank_diagnostics = {}
    if bank_entries:
        placements = records["placement"]
        if sorted(row["task"] for row in placements) != list(range(tasks)):
            raise ValueError(f"{path}: missing or repeated task placements")
        expected_reuse = args["occurrences"] // bank_entries
        expected_counts = {str(bank): expected_reuse for bank in range(bank_entries)}
        for row in placements:
            if row["bank_occurrences"] != expected_counts or any(
                row["type_ids"].count(bank) != expected_reuse for bank in range(bank_entries)
            ):
                raise ValueError(f"{path}: inconsistent motif reuse")
        gradients, = records["first_update"]
        norms = gradients["bank_gradient_norms"]
        if len(norms) != bank_entries or not all(norm >= 0 and math.isfinite(norm) for norm in norms):
            raise ValueError(f"{path}: missing finite gradients for a motif bank")
        zeros = [bank for bank, norm in enumerate(norms) if norm == 0]
        if gradients.get("zero_gradient_bank_ids", []) != zeros:
            raise ValueError(f"{path}: inconsistent zero-gradient diagnostics")
        bank_diagnostics["first_update"] = gradients
        if "zero_gradient_bank_ids" in gradients:
            changes, = records["bank_updates"]
            deltas = changes["bank_weight_delta_norms"]
            if len(deltas) != bank_entries or not all(delta >= 0 and math.isfinite(delta) for delta in deltas):
                raise ValueError(f"{path}: missing finite weight changes for a motif bank")
            changed = [bank for bank, delta in enumerate(deltas) if delta > 0]
            unchanged = [bank for bank, delta in enumerate(deltas) if delta == 0]
            if (changes["updates"] != evaluations[-1]["updates"]
                    or changes["changed_bank_ids"] != changed
                    or changes["unchanged_bank_ids"] != unchanged):
                raise ValueError(f"{path}: inconsistent bank weight diagnostics")
            bank_diagnostics["bank_updates"] = changes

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
        "train": train, "curve": curve, "bank_diagnostics": bank_diagnostics,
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
            for key in ("splits", "cuda_name", "gpu_memory_bytes", "task_rows", "topology_sha256"):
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
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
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
