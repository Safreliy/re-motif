"""Recompute the Mosaic XV dev summary from the published CSV files."""

import csv
import itertools
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(150701, 150707))
COMPACT = "compact_guided_none_packed"
COMBINED = "combined_guided_none_packed"
WIDE = "wide_none_none_explicit"
NARROW = "narrow_none_none_explicit"
BASE = "hier_both_none_none_packed"
A = "a_full_guided_none_packed"
B = "b_full_none_none_packed"
C = "c_fixed_none_none_packed"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run_data():
    rows = read("runs.csv")
    index = {r["run"]: r for r in rows}
    require(len(rows) == len(index) == 184, "expected 184 unique runs")
    groups = {}
    for run_id, row in index.items():
        budget, config_seed = run_id.split("_", 1)
        config, seed = config_seed.rsplit("_", 1)
        require(int(seed) in SEEDS and seed == row["seed"], run_id)
        require(config == "_".join(row[k] for k in ("variant", "capacity", "topology", "backend")), run_id)
        require(row["series"] == ("supplement" if budget == "xtok" else "principal"), run_id)
        require(row["context"] == "512" and row["dev_targets"] == "321863", run_id)
        require(int(row["train_tokens"]) == int(row["steps"]) * 8192, run_id)
        require(0 < float(row["dev_nll_sum"]) < math.inf and float(row["train_seconds"]) > 0, run_id)
        if budget == "wall":
            require(float(row["seconds_budget"]) == 48 and float(row["train_seconds"]) <= 48, run_id)
        else:
            require(float(row["seconds_budget"]) == 0 and int(row["steps"]) == (8192 if budget.startswith("scale") else 4096), run_id)
        groups.setdefault(budget, {}).setdefault(config, {})[int(seed)] = row
    require({k: len(v) for k, v in groups.items()} ==
            {"tok": 20, "wall": 2, "scale704": 2, "scale1024": 2, "xtok": 8}, "unexpected matrix")
    for budget, configs in groups.items():
        for seed_rows in configs.values():
            require(tuple(sorted(seed_rows)) == (SEEDS[:1] if budget.startswith("scale") else SEEDS), budget)
    return groups, index


def loss(row):
    return float(row["dev_nll_sum"]) / int(row["dev_targets"])


def exact_ci(differences):
    """Percentiles of all ordered bootstrap resamples. One seed has no interval."""
    n = len(differences)
    if n < 2:
        return None
    scores = sorted(map(mean, itertools.product(differences, repeat=n)))

    def percentile(q):
        index = q * (len(scores) - 1)
        left = int(index)
        return scores[left] + (index - left) * (scores[left + 1] - scores[left])

    return [percentile(0.025), percentile(0.975)]


def effect(title, differences):
    pct = 100 * math.expm1(mean(differences))
    ci = exact_ci(differences)
    interval = ""
    if ci:
        lo, hi = (100 * math.expm1(x) for x in ci)
        interval = f" [{lo:+.2f}%, {hi:+.2f}%]"
    print(f"{title:51} {pct:+7.2f}%{interval}")
    return pct


def paired(configs, candidate, control):
    return [loss(configs[candidate][s]) - loss(configs[control][s]) for s in SEEDS]


def check_bench(index):
    rows = read("inference.csv")
    require(len(rows) == 288, "expected 144 timing cases, each with two execution modes")
    grouped = {}
    for row in rows:
        cand, ref = (index[row[field]] for field in ("candidate_run", "reference_run"))
        require(cand["seed"] == ref["seed"], "inference seed")
        require(row["prefix"] == "256", "prefix")
        key = (cand["variant"], ref["variant"], row["execution"])
        items = grouped.setdefault(key, {})
        case = (int(cand["seed"]), row["dtype"], row["mode"], int(row["batch"]))
        require(case not in items, "repeated timing case")
        require(0 < float(row["ci95_low"]) <= float(row["speedup"]) <= float(row["ci95_high"]), case)
        items[case] = row
    require(len(grouped) == 6 and all(len(v) == 48 for v in grouped.values()), "inference coverage")
    combined = grouped["combined", "combined", "cuda_graph"]
    bf16_prefix = [float(row["speedup"]) for (seed, dtype, mode, batch), row in combined.items()
                   if (dtype, mode, batch) == ("bfloat16", "prefill", 1)]
    require(len(bf16_prefix) == 6 and min(bf16_prefix) > 1.22, "combined prefill")
    require(all(float(r["ci95_low"]) < 1.2 for variant in ("compact", "narrow")
                for r in grouped["compact", variant, "cuda_graph"].values()), "compact inference threshold")
    print(f"Combined prefill BF16 batch 1, captured on both sides: {min(bf16_prefix):.3f}–{max(bf16_prefix):.3f}x")


def main():
    groups, index = run_data()
    fixed = groups["tok"]
    timed = groups["wall"]
    print("136 principal runs, 48 supplementary runs. All scores are dev.")
    print("\nSame training tokens (33,554,432)")
    for key in (BASE, WIDE, NARROW, COMBINED, COMPACT, "evo_gradient_evo_gradient_none_packed"):
        values = list(fixed[key].values())
        ppl = math.exp(mean(map(loss, values)))
        speed = median(int(r["train_tokens"]) / float(r["train_seconds"]) for r in values)
        print(f"{key:39} {int(values[0]['params']):,} parameters   PPL {ppl:6.3f}   {speed:9,.0f} tokens/s")

    compression = 100 * (1 - int(fixed[COMPACT][SEEDS[0]]["params"]) / int(fixed[WIDE][SEEDS[0]]["params"]))
    print(f"Parameter savings vs wide: {compression:.2f}%")
    for candidate, control, expected in ((COMBINED, WIDE, 0.15), (COMPACT, WIDE, 2.93),
                                         (COMPACT, BASE, 5.25), (COMBINED, BASE, 2.41)):
        pct = effect(f"{candidate.split('_')[0]} vs {control.split('_')[0]}",
                     paired(fixed, candidate, control))
        require(abs(pct - expected) < 0.01, "PPL ratio differs")
    interaction = [loss(fixed[COMPACT][s]) - loss(fixed[A][s]) - loss(fixed[B][s])
                   - loss(fixed[C][s]) + 2 * loss(fixed[BASE][s]) for s in SEEDS]
    effect("ABC - A - B - C + 2 base, on the loss scale", interaction)
    print("\nSame training time (48 s)")
    pct = effect("compact vs narrow", paired(timed, COMPACT, NARROW))
    require(abs(pct - 17.19) < 0.01 and all(x > 0 for x in paired(timed, COMPACT, NARROW)), "wall ratio")
    for key in (COMPACT, NARROW):
        print(key, int(median(int(x["train_tokens"]) for x in timed[key].values())), "tokens (median)")

    print("\nScale (67,108,864 training tokens, one seed per comparison)")
    for label in ("scale704", "scale1024"):
        for key in ("compact_guided_select_packed", NARROW):
            row = groups[label][key][SEEDS[0]]
            print(f"{label} {key:30} {int(row['params']):,} weights  PPL {math.exp(loss(row)):5.2f}  "
                  f"{float(row['train_seconds']):7.1f} s  LR {row['lr']}")
    print("\nInference (144 cases)")
    check_bench(index)


if __name__ == "__main__":
    main()
