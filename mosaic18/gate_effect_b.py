"""Paired dev contrasts for 512/640 x identity/gate, one tuning seed."""
from pathlib import Path
import argparse
import csv
import sys
import numpy as np

if __package__:
    from .compare_b import load
else:
    from compare_b import load


def contrasts(nll, sizes):
    idx = np.random.default_rng(180704).integers(len(sizes), size=(10000, len(sizes)))
    effects = {"gate512": nll[1]-nll[0], "gate640": nll[3]-nll[2],
               "640_vs_512_with_gate": nll[3]-nll[1]}
    effects["interaction"] = effects["gate640"] - effects["gate512"]
    for name, delta in effects.items():
        draws = delta[idx].sum(axis=1)/sizes[idx].sum(axis=1)
        low, high = np.percentile(100*np.expm1(draws), [2.5, 97.5])
        yield dict(effect=name, pct=100*np.expm1(delta.sum()/sizes.sum()),
                   dev_low_pct=low, dev_high_pct=high)


def analyze(root):
    names = ("w512g05", "w512_gate", "w640g05", "w640_gate")
    runs = [load(root/name) for name in names]
    t = min(r["seconds"] for _, _, _, r in runs)
    common = []
    for name, (pair, y, start, r) in zip(names, runs):
        if pair != runs[0][0] or r["variant"] != "width_bank:"+name.removesuffix("g05"):
            raise ValueError(f"Mismatched pilot: {name}")
        if name.endswith("gate") and r["groups"]["local"]["lr_scale"] != 1.5:
            raise ValueError(f"Mismatched gate LR: {name}")
        if not start <= t <= r["seconds"]:
            raise ValueError("No overlap")
        alpha = (t-start)/(r["seconds"]-start)
        common.append((1-alpha)*y[0]+alpha*y[1])
    sizes = np.array([size for _, size in runs[0][0]["docs"]])
    for budget, losses in [("2048_steps", [y[1] for _, y, _, _ in runs]),
                           (f"{t:.6f}s_interpolated", common)]:
        for row in contrasts(losses, sizes):
            yield dict(budget=budget, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    rows = list(analyze(p.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
