"""Audit logged endpoints, pair complete cohorts and plot every replicate."""
from collections import defaultdict
import csv
import json
import math
from statistics import fmean, median, stdev

ERRORS = ("val_mse", "test_mse", "ood_mse")
RESOURCES = ("train_s", "wall_s", "peak_allocated_bytes", "peak_reserved_bytes")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, context):
    if not condition:
        raise ValueError(context)


def load_run(folder):
    row = json.loads((folder / "metrics.json").read_text())
    require(row["run_id"] == folder.name, folder)
    curve = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()]
    steps = [c["step"] for c in curve]
    require(steps == sorted(set(steps)) and steps[-1] == row["steps"], folder)
    require(steps == list(range(0, row["steps"]+1, row["log_every"])), folder)
    require(curve[0]["val_mse"] == row["initial_val_mse"], folder)
    require(curve[-1]["elapsed_s"] == row["train_s"], folder)
    for point in curve:
        for key in ("train_mse", "val_mse", "elapsed_s"):
            if key == "train_mse" and point["step"] == 0 and point.get(key) is None:
                continue
            require(math.isfinite(point[key]) and point[key] >= 0, (folder, point))
    for key in ERRORS + RESOURCES + ("params", "macs"):
        require(math.isfinite(row[key]) and row[key] >= 0, (folder, key))
    require(row["peak_reserved_bytes"] >= row["peak_allocated_bytes"], folder)
    require(math.isclose(row["val_mse"], curve[-1]["val_mse"], rel_tol=1e-5), folder)
    return row, curve


def aggregate(label, cohort):
    first = next(iter(cohort.values()))
    result = dict(model=label, repeats=len(cohort))
    for key in ("params", "macs", "steps", "batch_size"):
        require(all(row[key] == first[key] for row in cohort.values()), (label, key))
        result[key] = first[key]
    for key in ERRORS:
        result[key] = fmean(row[key] for row in cohort.values())
    for key in RESOURCES:
        result[key + "_median"] = median(row[key] for row in cohort.values())
    return result


def compare(groups, reference, candidate):
    """Candidate minus reference. Negative deltas indicate lower MSE."""
    a, b = groups[reference], groups[candidate]
    require(a.keys() == b.keys(), (reference, candidate, a.keys() ^ b.keys()))
    pairs = []
    for seed in sorted(a):
        left, right = a[seed], b[seed]
        for key in ("seed", "data_seed", "batch_seed", "steps", "batch_size", "device", "lr", "data_sha256", "batch_sha256",
                    "source_sha256", "optimizer", "n_train", "n_eval", "dim"):
            require(left[key] == right[key], (reference, candidate, seed, key))
        delta = dict(reference=reference, candidate=candidate, seed=seed,
                     left=left["run_id"], right=right["run_id"])
        for key in ERRORS:
            delta[key] = right[key] - left[key]
        for key in ("params", "macs", "train_s", "peak_allocated_bytes"):
            delta[key + "_ratio"] = right[key] / left[key]
        pairs.append(delta)
    summary = dict(reference=reference, candidate=candidate, n=len(pairs))
    for key in ERRORS:
        values = [pair[key] for pair in pairs]
        summary[key] = fmean(values)
        summary[key + "_sd"] = stdev(values) if len(values) > 1 else None
        summary[key + "_min"] = min(values)
        summary[key + "_max"] = max(values)
        summary[key + "_wins"] = sum(value < 0 for value in values)
    return pairs, summary


def plot(path, groups, curves):
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter
    cols = min(3, len(groups))
    fig = Figure(figsize=(4 * cols, 2.25 * math.ceil(len(groups) / 3) + 0.9), dpi=150)
    axes = fig.subplots(math.ceil(len(groups) / 3), cols, sharex=True, sharey=True, squeeze=False)
    keys = [("train_mse", "#c55b23", "Обучение"), ("val_mse", "#086f83", "Валидация")]
    for ax, (label, cohort) in zip(axes.flat, groups.items()):
        ax.set_title(label, loc="left", fontsize=11)
        ax.spines[:].set_visible(False)
        ax.grid(True, alpha=.25)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}") if cols == 1 else "")
        steps = next(iter(cohort.values()))["steps"]
        ax.set_xticks([i * steps // 4 for i in range(5)])
        ax.tick_params(labelbottom=True)
        for key, color, name in keys:
            means = defaultdict(list)
            grids = set()
            for row in cohort.values():
                data = [(c["step"], c[key]) for c in curves[row["run_id"]] if c.get(key) is not None]
                x, y = zip(*data)
                grids.add(x)
                ax.plot(x, y, color=color, alpha=.23, linewidth=.8)
                for step, loss in data:
                    means[step].append(loss)
            require(len(grids) == 1, label)
            ax.plot(list(means), list(map(fmean, means.values())), color=color, label=name, linewidth=1.8)
    for ax in list(axes.flat)[len(groups):]:
        ax.remove()
    fig.supylabel("MSE · логарифмическая шкала", fontsize=11)
    fig.supxlabel("Шаг оптимизатора", fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               title="Тонкие линии — повторы, толстые — среднее" if cols > 1 else None, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - .65 / fig.get_figheight()))
    fig.savefig(path)


def plot_effects(path, pairs, suffixes):
    """Within-seed contrasts, with no independence assumption between fields."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    fig = Figure(figsize=(11, 6), dpi=150)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    for ax, key, title in zip(axes, ("test_mse", "ood_mse"), ("Знакомые тройки", "Новые тройки")):
        ax.set_title(title, fontsize=12)
        ax.axvline(0, color="#263947", linewidth=1.3)
        ax.grid(axis="x", alpha=.25)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        for i, suffix in enumerate(suffixes):
            if i % 2 == 0:
                ax.axhspan(-i-.5, -i+.5, color="#f1f5f9", zorder=-1)
            for j, (control, name, color) in enumerate((
                ("U", "Независимые веса", "#154d87"),
                ("H", "Однородные", "#b64c20"),
                ("M", "Плотная сеть", "#007e66"),
            )):
                y = -i + (1-j)*.27
                xs = [p[key] for p in pairs if p["reference"] == "S"+suffix and p["candidate"] == control+suffix]
                ax.plot([min(xs), max(xs)], [y, y], linewidth=1.2, color=color)
                ax.scatter(xs, [y]*len(xs), facecolors="white", edgecolors=color, s=20, zorder=3)
                ax.scatter(fmean(xs), y, marker="D", color=color, label=name if i == 0 else None, s=28, zorder=4)
        ax.set_yticks([-i for i in range(len(suffixes))], labels=["S"+s for s in suffixes])
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(-len(suffixes)+.5, .5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               title="Разность MSE · контроль минус S     ○ повтор     ◆ среднее", frameon=False)
    fig.supxlabel("← ниже ошибка контроля                         ниже ошибка S →", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(path)
