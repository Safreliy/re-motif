"""Run from the repository root with python -B -m analysis_tiles.run."""
import argparse
import json

from .graph import budget, render, signals, topology, usage
from pathlib import Path

from .metrics import compare, load_run, plot, plot_effects, require, table
from .tables import summaries

FIELDS = {"4": (8, 12, 1), "8": (8, 12, 2), "16": (8, 12, 4),
          "8-16x12": (16, 12, 2), "8-8x24": (8, 24, 2), "8-16x24": (16, 24, 2)}
VARIANTS = {"S": "shared", "U": "untied", "H": "homogeneous", "M": "dense"}
DESIGN = {prefix + suffix: (v, *spec) for suffix, spec in FIELDS.items()
          for prefix, v in VARIANTS.items()}
SEEDS = {701, 702, 703}


def comparisons():
    for suffix in FIELDS:
        for control in "UHM":
            yield "S" + suffix, control + suffix
    for variant in VARIANTS:
        for start, end in (("4", "8"), ("8", "16"), ("4", "16"), ("8", "8-16x12"),
                           ("8", "8-8x24"), ("8", "8-16x24"),
                           ("8-16x12", "8-16x24"), ("8-8x24", "8-16x24")):
            yield variant + start, variant + end


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {key: {} for key in DESIGN}
    curves, pilot = {}, {}
    names = {v: k for k, v in DESIGN.items()}
    for path in sorted(root.glob("*/metrics.json")):
        row, curve = load_run(path.parent)
        curves[row["run_id"]] = curve
        if row["stage"] == "pilot":
            group = pilot
        else:
            require(row["stage"] == "main", path)
            group = groups[names[row["variant"], row["depth"], row["width"], row["copies"]]]
        require(row["seed"] not in group, path)
        group[row["seed"]] = row
    require(pilot.keys() == {700}, "Unexpected pilot")
    for label, group in groups.items():
        require(group.keys() == SEEDS, (label, group.keys()))
    pairs, effects = [], []
    for left, right in comparisons():
        rows, effect = compare(groups, left, right)
        pairs.extend(rows)
        effects.append(effect)
    all_groups = {"pilot": pilot, **groups}
    graphs, runs, types = {}, [], []
    for label, group in all_groups.items():
        base = "S" + label[1:]
        for row in group.values():
            folder = root / row["run_id"]
            graph = json.loads((folder / "graph.json").read_text())
            require(graph == graphs.setdefault(label, graph), folder)
            budget(graph, row)
            require(min(row["delta_norm"].values()) > 0, folder)
            if label == "pilot":
                signals(graph, json.loads((folder / "signals.json").read_text()))
            if label.startswith("U"):
                require(row["initial_val_mse"] == groups[base][row["seed"]]["initial_val_mse"], folder)
            runs.append(dict(model=label, **{k: row[k] for k in (
                "run_id", "seed", "initial_val_mse", "val_mse", "test_mse", "ood_mse",
                "params", "macs", "train_s", "wall_s", "peak_allocated_bytes", "peak_reserved_bytes",
                "data_sha256", "batch_sha256")}))
        if label.startswith("M"):
            require(graph["target_params"] == groups[base][701]["params"], graph)
            continue
        if label.startswith(("U", "H")):
            shared = graphs[base]
            require(topology(graph) == topology(shared), label)
            for p, q in zip(graph["placements"], shared["placements"]):
                name = q["type"] + ("_" + str(p["id"]) if label.startswith("U") else "")
                require(p["type"] == name, label)
            if label.startswith("H"):
                require(graph["parameters"] == shared["parameters"], label)
        if (graph["depth"], graph["width"]) == (8, 12):
            require(topology(graph) == topology(graphs["S4"]), label)
        render(out / f"{label}.svg", label, graph)
        types.extend(usage(label, graph))
    for label in (k for k in groups if k.startswith("S8-")):
        require(sorted(graphs[label]["types"], key=lambda t: t["name"]) ==
                sorted(graphs["S8"]["types"], key=lambda t: t["name"]), label)
    table(out / "runs.csv", runs)
    table(out / "types.csv", types)
    summaries(out, all_groups, graphs, effects)
    table(out / "pairs.csv", pairs)
    table(out / "effects.csv", effects)
    plot_effects(out / "effects.png", pairs, FIELDS)
    for name, fields in (("bank", list(FIELDS)[:3]), ("growth", list(FIELDS)[3:])):
        selected = {k+s: groups[k+s] for k in VARIANTS for s in fields}
        plot(out / f"{name}.png", selected, curves)
    plot(out / "pilot.png", {"pilot": pilot}, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/tiles"))
    parser.add_argument("--out", type=Path, default=Path("report_tiles"))
    main(**vars(parser.parse_args()))
