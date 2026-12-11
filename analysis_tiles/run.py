"""Run from the repository root with python -B -m analysis_tiles.run."""
import argparse
from pathlib import Path

from .metrics import aggregate, compare, load_run, plot, require, table

DESIGN = {
    "S4": ("shared", 8, 12, 1),
    "S8": ("shared", 8, 12, 2),
    "S16": ("shared", 8, 12, 4),
    "U": ("untied", 8, 12, 2),
    "H": ("homogeneous", 8, 12, 2),
    "MLP": ("dense", 8, 12, 2),
    "S8-16x12": ("shared", 16, 12, 2),
    "S8-8x24": ("shared", 8, 24, 2),
    "S8-16x24": ("shared", 16, 24, 2),
}
SEEDS = {701, 702, 703}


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
    require(pilot, "Missing pilot")
    for label, group in groups.items():
        require(group.keys() == SEEDS, (label, group.keys()))
    pairs, effects = [], []
    for label in groups:
        if label != "S8":
            rows, effect = compare(groups, "S8", label)
            pairs.extend(rows)
            effects.append(effect)
    all_groups = {"pilot": pilot, **groups}
    table(out / "summary.csv", [aggregate(k, v) for k, v in all_groups.items()])
    table(out / "pairs.csv", pairs)
    table(out / "effects.csv", effects)
    plot(out / "curves.png", groups, curves)
    plot(out / "pilot.png", {"pilot": pilot}, curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/tiles"))
    parser.add_argument("--out", type=Path, default=Path("report_tiles"))
    main(**vars(parser.parse_args()))
