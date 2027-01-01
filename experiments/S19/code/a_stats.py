"""Paired A contrasts with independent seed and document uncertainty."""
from math import log, sqrt
from statistics import mean, stdev

import numpy as np

T95_DF2 = 4.302652729696142


def aggregate(qualities, seeds, settings, comparisons):
    """qualities is keyed by (seed, arm), with a shared fixed WT document panel."""
    first = next(iter(qualities.values()))
    keys = [d["document_sha256"] for d in first["documents"]]
    counts = np.array([d["target_bytes"] for d in first["documents"]], dtype=np.int64)
    if not len(keys) or len(set(keys)) != len(keys) or min(counts) <= 0:
        raise ValueError("A WT scoring panel is not unique and nonempty")
    losses = {}
    for (seed, arm), quality in qualities.items():
        docs = quality["documents"]
        if [d["document_sha256"] for d in docs] != keys or [d["target_bytes"] for d in docs] != list(counts):
            raise ValueError(f"Unpaired A WT score for {seed}, {arm}")
        terms = np.array([d["nll_sum"] for d in docs])
        if not np.isfinite(terms).all() or (terms < 0).any():
            raise ValueError("Invalid NLL term")
        from math import fsum
        if fsum(terms) != quality["nll_sum"] or int(counts.sum()) != quality["target_bytes"]:
            raise ValueError("A WT NLL aggregate does not match its documents")
        if fsum(terms) / (int(counts.sum()) * log(2)) != quality["bits_per_byte"]:
            raise ValueError("A WT bpb aggregate does not match its documents")
        losses[seed, arm] = terms
    rng = np.random.default_rng(settings["document_bootstrap_seed"])
    draw_count = settings["document_bootstrap_replicates"]
    draws = rng.multinomial(len(keys), np.repeat(1. / len(keys), len(keys)), size=draw_count)
    denominators = (draws @ counts) * log(2)
    draws = draws.astype(np.float64)
    results = {}
    for treatment, control in comparisons:
        paired = np.stack([losses[seed, control] - losses[seed, treatment] for seed in seeds])
        per_seed = paired.sum(axis=1) / (int(counts.sum()) * log(2))
        effect = mean(per_seed)
        radius = T95_DF2 * stdev(per_seed) / sqrt(len(seeds))
        sampled = (draws @ paired.T) / denominators[:, None]
        results[f"{treatment}_vs_{control}"] = {
            "gain_bpb": effect,
            "relative_bpb_reduction": effect / mean(qualities[seed, control]["bits_per_byte"]
                                                    for seed in seeds),
            "paired_seed_t95_bpb": [effect - radius, effect + radius],
            "paired_document_bootstrap95_bpb": np.quantile(sampled.mean(axis=1), [.025, .975]).tolist(),
            "practical_threshold_bpb": settings["primary_practical_gain_bpb"],
            "by_seed": {str(seed): {"gain_bpb": float(value),
                                   "paired_document_bootstrap95_bpb": interval.tolist()}
                        for seed, value, interval in zip(
                            seeds, per_seed, np.quantile(sampled, [.025, .975], axis=0).T, strict=True)},
        }
    return {"wt_documents": len(keys), "target_bytes_per_seed": int(counts.sum()),
            "contrasts": results}


def comparisons_for(series, arms):
    if series == "seconds":
        return [("multi", "equal"), ("multi", "static")]
    if series == "extension":
        return [("matched_edges", "multi"), ("matched_edges", "equal")]
    return [("multi", arm) for arm in arms if arm != "multi"] + [("static", "local")]
