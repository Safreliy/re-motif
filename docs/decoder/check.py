"""Recompute the XIV table from per-document losses. No model or GPU needed."""

import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "mosaic14" / "raw"
SEEDS = (101, 113, 127, 139, 151, 163)
# Two-sided 95% paired t interval on log PPL ratios, df = 5.
T_CRIT = 2.570582
TABLE = {
    "wide": (49.097, 52.769),
    "narrow": (49.647, 46.013),
    "flat_both": (49.573, 58.258),
    "hier_both": (48.527, 57.055),
    "evo_gradient": (48.035, None),
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read_scores():
    manifest = json.loads((RAW / "seal/check2.json").read_bytes())["manifest_sha256"]
    scores = defaultdict(dict)
    counts = None
    paths = sorted(RAW.glob("*/sealed.jsonl"))
    require(len(paths) == 138, "expected 138 holdout evaluations")
    for path in paths:
        data = json.loads(path.read_bytes())
        method, seed = data["name"].rsplit("_", 1)
        seed = int(seed)
        require(data["name"] == path.parent.name and seed == data["seed"], path)
        require(data["manifest_sha256"] == manifest, path)
        require(seed not in scores[method], path)
        if not method.startswith("wall_"):
            require(data["tokens"] == 33_554_432 and data["step"] == 4096, path)
        docs = data["docs"]
        sizes = {d["id"]: d["n_tokens"] for d in docs}
        if counts is None:
            counts = sizes
        require(len(docs) == len(sizes) == 128 and counts == sizes, path)
        n = sum(sizes.values())
        require(n == data["n_tokens"] == 670_806, path)
        loss = math.fsum(d["nll_sum"] for d in docs)
        require(math.isclose(loss, data["nll_sum"], rel_tol=1e-6), path)
        ppl = math.exp(loss / n)
        require(math.isclose(ppl, data["ppl"], rel_tol=1e-6), path)
        scores[method][seed] = ppl
    for name, group in scores.items():
        expected = SEEDS[:2] if name.startswith("large_") else SEEDS
        require(tuple(sorted(group)) == expected, name)
    return scores


def compare(scores, candidate, baseline):
    diffs = [math.log(scores[candidate][s] / scores[baseline][s]) for s in SEEDS]
    mean = stats.mean(diffs)
    radius = T_CRIT * stats.stdev(diffs) / math.sqrt(len(diffs))
    pct, lo, hi = [100 * math.expm1(v) for v in (mean, mean - radius, mean + radius)]
    wins = sum(v < 0 for v in diffs)
    print(f"{candidate} vs {baseline}: {pct:+.2f}% [{lo:+.2f}%, {hi:+.2f}%], wins {wins}/6")


def main():
    scores = read_scores()
    print("Checked 138 evaluations. Geometric mean PPL by training budget")
    print(f"{'model':16} {'33.55M tokens':>14} {'48 s':>10}")
    for model, row in TABLE.items():
        values = []
        for prefix, expected in zip(("", "wall_"), row):
            key = prefix + model
            if expected is None:
                require(key not in scores, key)
                values.append("-")
                continue
            ppl = stats.geometric_mean(scores[key].values())
            require(round(ppl, 3) == expected, f"{key}: {ppl} vs {expected}")
            values.append(f"{ppl:.3f}")
        print(f"{model:16} {values[0]:>14} {values[1]:>10}")
    for control in ("wide", "narrow", "flat_both", "tied"):
        compare(scores, "hier_both", control)
    for control in ("evo_unchanged", "evo_random"):
        compare(scores, "evo_gradient", control)
    compare(scores, "c_fixed", "hier_both")
    compare(scores, "c_slow", "c_fixed")
    compare(scores, "wall_hier_both", "wall_narrow")


if __name__ == "__main__":
    main()
