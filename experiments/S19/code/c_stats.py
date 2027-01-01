"""Paired C estimates from the document and chapter ledgers."""
from math import sqrt
from statistics import mean, stdev

import numpy as np

from b_stats import LOG2, T95_DF2, contrast, validate

COMPARISONS = (
    ("auto_logistic", "base"), ("auto_bigram_nb", "base"),
    ("auto_logistic", "auto_bigram_nb"), ("auto_logistic", "constant_dev"),
    ("auto_logistic", "random"), ("oracle_domain", "auto_logistic"),
    ("oracle_domain", "base"),
)


def stratified_macro(grid, cfg, left, right):
    """Equal-domain effect and stratified chapter/document bootstrap at fixed seeds."""
    seeds, domains = cfg["seeds"], cfg["domains"]
    rng = np.random.default_rng(cfg["bootstrap_seed"] + 1)
    effects, bootstraps = [], []
    for domain in domains:
        keys, counts, _ = validate(grid[seeds[0], domain, right])
        groups = sorted({group for _, group in keys})
        index = {group: i for i, group in enumerate(groups)}
        owners = np.array([index[group] for _, group in keys])
        target_size = np.bincount(owners, weights=counts, minlength=len(groups))
        deltas = []
        for seed in seeds:
            pair = []
            for mode in (right, left):
                ids, size, terms = validate(grid[seed, domain, mode])
                if ids != keys or not np.array_equal(size, counts):
                    raise ValueError("Unpaired C macro ledgers")
                pair.append(terms)
            deltas.append(np.bincount(owners, weights=pair[0] - pair[1], minlength=len(groups)))
        per_group = np.stack(deltas)
        draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)),
                                size=cfg["bootstrap_replicates"])
        effects.append(per_group.sum(1) / (counts.sum() * LOG2))
        bootstraps.append((draws @ per_group.T) / ((draws @ target_size)[:, None] * LOG2))

    per_seed = np.mean(effects, axis=0).tolist()
    boot = np.mean(bootstraps, axis=0)
    effect = mean(per_seed)
    seed_radius = T95_DF2 * stdev(per_seed) / sqrt(len(seeds))
    macro_bpb = mean(grid[seed, domain, right]["bits_per_byte"] for domain in domains for seed in seeds)
    return {"gain_bpb": effect, "relative_bpb_reduction": effect / macro_bpb,
            "paired_seed_t95_bpb": [effect - seed_radius, effect + seed_radius],
            "paired_cluster_bootstrap95_bpb": np.quantile(boot.mean(1), [.025, .975]).tolist(),
            "cluster_unit": "stratified chapters for PG and documents for WT/Brown",
            "practical_threshold_bpb": cfg["utility_bpb"],
            "by_seed": {str(seed): {"gain_bpb": gain,
                                    "paired_cluster_bootstrap95_bpb": interval.tolist()}
                        for seed, gain, interval in zip(
                            seeds, per_seed, np.quantile(boot, [.025, .975], axis=0).T, strict=True)}}


def summarize(grid, cfg):
    by_seed = {}
    seeds, domains = cfg["seeds"], cfg["domains"]
    modes = list(dict.fromkeys(mode for _, _, mode in grid))
    views = list(dict.fromkeys(view for _, view, _ in grid))
    for seed in seeds:
        by_seed[str(seed)] = {}
        for view in views:
            by_seed[str(seed)][view] = {
                mode: {k: v for k, v in grid[seed, view, mode].items() if k != "documents"}
                for mode in modes
            }
        by_seed[str(seed)]["mixture_equal_domain"] = {
            mode: {"bits_per_byte": mean(grid[seed, domain, mode]["bits_per_byte"] for domain in domains)}
            for mode in modes
        }
    contrasts = {}
    for view in (*domains, "mixture_pooled", "mixture_equal_domain", "stress_all", "unknown"):
        contrasts[view] = {}
        for left, right in COMPARISONS:
            if view == "mixture_equal_domain":
                result = stratified_macro(grid, cfg, left, right)
            else:
                result = contrast([grid[s, view, left] for s in seeds], [grid[s, view, right] for s in seeds],
                                  seeds, view, cfg)
                if view in ("mixture_pooled", "stress_all", "unknown"):
                    result["cluster_unit"] = "chapters for PG and documents for WT/Brown"
            contrasts[view][f"{left}_vs_{right}"] = result
    recover = {}
    for key, cells in contrasts.items():
        ceiling = cells["oracle_domain_vs_base"]["gain_bpb"]
        recover[key] = cells["auto_logistic_vs_base"]["gain_bpb"] / ceiling if ceiling > 0 else None
    return {"by_seed": by_seed, "contrasts": contrasts, "oracle_gain_recovery": recover}
