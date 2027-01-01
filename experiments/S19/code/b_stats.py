"""Recompute paired B effects with seed and document/chapter uncertainty."""
from math import fsum, log, sqrt
from statistics import mean, stdev

import numpy as np

T95_DF2 = 4.302652729696142
LOG2 = log(2)


def validate(quality):
    docs = quality["documents"]
    keys = [(item["document_sha256"], item["group_sha256"]) for item in docs]
    counts = np.array([item["target_bytes"] for item in docs], dtype=np.int64)
    terms = np.array([item["nll_sum"] for item in docs])
    if (not keys or len({key for key, _ in keys}) != len(keys) or min(counts) <= 0
            or not np.isfinite(terms).all() or (terms < 0).any()):
        raise ValueError("Invalid B document ledger")
    targets, nll = int(counts.sum()), fsum(terms)
    if ((targets, nll) != (quality["target_bytes"], quality["nll_sum"])
            or nll / (targets * LOG2) != quality["bits_per_byte"]):
        raise ValueError("B metrics disagree with document ledger")
    return keys, counts, terms


def contrast(treatment, control, seeds, domain, cfg, full=None):
    keys, counts, _ = validate(control[0])
    clusters = sorted({group for _, group in keys})
    cluster_column = {group: index for index, group in enumerate(clusters)}
    owners = np.array([cluster_column[group] for _, group in keys])
    bucket_counts = np.bincount(owners, weights=counts, minlength=len(clusters))
    losses = []
    full_gains = []
    for index, (adapted, base) in enumerate(zip(treatment, control, strict=True)):
        terms = []
        for quality in (adapted, base) if full is None else (adapted, base, full[index]):
            ids, numbers, vector = validate(quality)
            if ids != keys or not np.array_equal(numbers, counts):
                raise ValueError("Unpaired B document comparison")
            terms.append(vector)
        losses.append(np.bincount(owners, weights=terms[1] - terms[0], minlength=len(clusters)))
        if full is not None:
            full_gains.append(np.bincount(owners, weights=terms[1] - terms[2],
                                          minlength=len(clusters)))
    gains = np.stack(losses)
    denominator = int(counts.sum()) * LOG2
    per_seed = gains.sum(1) / denominator
    average = float(per_seed.mean())
    spread = T95_DF2 * stdev(per_seed.tolist()) / sqrt(len(seeds))
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.multinomial(len(clusters), np.repeat(1 / len(clusters), len(clusters)),
                            size=cfg["bootstrap_replicates"])
    boot_denom = (draws @ bucket_counts) * LOG2
    samples = (draws @ gains.T) / boot_denom[:, None]
    output = {
        "gain_bpb": average,
        "relative_bpb_reduction": average / mean(item["bits_per_byte"] for item in control),
        "paired_seed_t95_bpb": [average - spread, average + spread],
        "paired_cluster_bootstrap95_bpb": np.quantile(samples.mean(1), [.025, .975]).tolist(),
        "cluster_unit": "chapter" if domain.startswith("pg_") else "document",
        "clusters": len(clusters), "documents": len(keys), "target_bytes_each": int(counts.sum()),
        "practical_threshold_bpb": cfg["utility_bpb"],
        "by_seed": {
            str(seed): {"gain_bpb": float(value),
                        "paired_cluster_bootstrap95_bpb": interval.tolist()}
            for seed, value, interval in zip(
                seeds, per_seed, np.quantile(samples, [.025, .975], axis=0).T, strict=True)
        },
    }
    if full is not None:
        denominator_by_seed = np.stack(full_gains).sum(1) / denominator
        full_average = float(denominator_by_seed.mean())
        output["mean_full_gain_bpb"] = full_average
        output["full_gain_recovery_pooled"] = average / full_average if full_average > 0 else None
        for seed, low, high in zip(seeds, per_seed, denominator_by_seed, strict=True):
            output["by_seed"][str(seed)]["full_gain_bpb"] = float(high)
            output["by_seed"][str(seed)]["full_gain_recovery"] = float(low / high) if high > 0 else None
    return output


def summarize(grid, selections, primary_fixed, cfg):
    domains, seeds = cfg["domains"], cfg["seeds"]
    matrix, primary, fixed = {}, {}, {}
    for series in ("positions", "seconds"):
        series_grid = selections[series]
        matrix[series] = {}
        for seed in seeds:
            rows = {"wt": {domain: grid[f"base/{seed}", domain]["bits_per_byte"] for domain in domains}}
            for profile in domains[1:]:
                for arm in cfg["arms"]:
                    key = series_grid[str(seed)][profile][arm]
                    rows[f"{profile}/{arm}"] = {domain: grid[key, domain]["bits_per_byte"]
                                               for domain in domains}
            matrix[series][str(seed)] = rows

        primary[series], fixed[series] = {}, {}
        for profile in domains[1:]:
            primary[series][profile], fixed[series][profile] = {}, {}
            for domain in domains:
                base = [grid[f"base/{seed}", domain] for seed in seeds]
                values = {arm: [grid[series_grid[str(seed)][profile][arm], domain] for seed in seeds]
                          for arm in cfg["arms"]}
                comparisons = [("projected", "base"), ("ste", "base"), ("low_rank", "base"),
                               ("full", "base"), ("projected", "ste"), ("projected", "low_rank"),
                               ("projected", "full")]
                primary[series][profile][domain] = {
                    f"{left}_vs_{right}": contrast(
                        values[left], base if right == "base" else values[right], seeds, domain, cfg,
                        full=values["full"] if left == "projected" and right == "base"
                        and profile == domain else None)
                    for left, right in comparisons
                }
            base = [grid[f"base/{seed}", profile] for seed in seeds]
            fixed_map = primary_fixed[series]
            values = {arm: [grid[fixed_map[str(seed)][profile][arm], profile] for seed in seeds]
                      for arm in cfg["arms"]}
            fixed[series][profile] = {
                f"{left}_vs_{right}": contrast(
                    values[left], base if right == "base" else values[right], seeds, profile, cfg,
                    full=values["full"] if left == "projected" and right == "base" else None)
                for left, right in comparisons
            }
    return {"selected_matrix_bpb": matrix, "selected_contrasts": primary,
            "fixed_anchor_target_contrasts": fixed}
