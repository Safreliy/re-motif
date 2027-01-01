"""Paired document and seed estimates for the S17 factorial grid."""
import math
from statistics import mean, stdev

import numpy as np


LN2 = math.log(2)
T95_DF2 = 4.302652729696142
PAIRS = {
    "live_vs_local_learned": ("live-learned", "local-learned"),
    "live_vs_static_learned": ("live-learned", "static-learned"),
    "routing_live": ("live-learned", "live-frozen"),
    "routing_local": ("local-learned", "local-frozen"),
    "routing_static": ("static-learned", "static-frozen"),
    "static_vs_local_learned": ("static-learned", "local-learned"),
    "static_vs_local_frozen": ("static-frozen", "local-frozen"),
    "live_vs_static_frozen": ("live-frozen", "static-frozen"),
    "live_vs_local_frozen": ("live-frozen", "local-frozen"),
    "live_vs_scalar": ("live-learned", "scalar"),
    "live_vs_random": ("live-learned", "random-learned"),
}
COEFFICIENTS = {name: {control: 1, treatment: -1} for name, (treatment, control) in PAIRS.items()}
COEFFICIENTS["interaction"] = {
    "live-frozen": 1, "live-learned": -1, "static-frozen": -1, "static-learned": 1,
}


def validate_quality(quality, keys, targets):
    documents = quality["documents"]
    if [doc["document_sha256"] for doc in documents] != keys:
        raise ValueError("Unpaired document order or selection")
    if [doc["target_bytes"] for doc in documents] != targets:
        raise ValueError("Unpaired document target counts")
    terms = [doc["nll_sum"] for doc in documents]
    if not all(math.isfinite(term) and term >= 0 for term in terms):
        raise ValueError("Invalid document NLL")
    nll = math.fsum(terms)
    total = sum(targets)
    if (quality["nll_sum"], quality["target_bytes"], quality["nll_per_byte"], quality["bits_per_byte"]) != (
        nll, total, nll / total, nll / (total * LN2)
    ):
        raise ValueError("Quality total disagrees with document sums")
    return terms


def summarize(qualities, anchors, seeds, arms, settings):
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("The seed interval requires exactly three independently paired seeds")
    first = qualities[anchors[0], seeds[0], arms[0]]
    keys = [doc["document_sha256"] for doc in first["documents"]]
    targets = [doc["target_bytes"] for doc in first["documents"]]
    if len(set(keys)) != len(keys) or not targets or min(targets) <= 0:
        raise ValueError("Invalid evaluation document inventory")
    losses = {key: np.array(validate_quality(quality, keys, targets)) for key, quality in qualities.items()}
    rng = np.random.default_rng(settings["document_bootstrap_seed"])
    draws = rng.multinomial(len(keys), [1.0 / len(keys)] * len(keys),
                            size=settings["document_bootstrap_replicates"]).astype(np.float64)
    draw_targets = draws @ targets
    total = sum(targets)
    summary = {}
    for anchor in anchors:
        points, contrasts = {}, {}
        for arm in arms:
            by_seed = [qualities[anchor, seed, arm] for seed in seeds]
            sum_nll = math.fsum(quality["nll_sum"] for quality in by_seed)
            points[arm] = {
                "nll_sum_across_seeds": sum_nll,
                "target_bytes_across_seeds": len(seeds) * total,
                "bits_per_byte": sum_nll / (len(seeds) * total * LN2),
                "bits_per_byte_by_seed": {str(seed): record["bits_per_byte"]
                                          for seed, record in zip(seeds, by_seed, strict=True)},
            }
        for name, coefficients in COEFFICIENTS.items():
            terms = np.stack([sum(coefficient * losses[anchor, seed, arm]
                                  for arm, coefficient in coefficients.items()) for seed in seeds])
            delta_total = [math.fsum(row) for row in terms]
            effect_by_seed = [delta / (total * LN2) for delta in delta_total]
            effect = mean(effect_by_seed)
            sd = stdev(effect_by_seed)
            half_width = T95_DF2 * sd / math.sqrt(len(seeds))
            resampled = (draws @ terms.T) / (draw_targets[:, None] * LN2)
            pooled_interval = np.quantile(resampled.mean(axis=1), [0.025, 0.975]).tolist()
            seed_intervals = np.quantile(resampled, [0.025, 0.975], axis=0).T.tolist()
            contrasts[name] = {
                "coefficients": coefficients,
                "nll_sum_delta_across_seeds": math.fsum(delta_total),
                "nll_delta_nats_per_byte": mean(delta_total) / total,
                "bits_per_byte_gain": effect,
                "paired_seed_sd_bits_per_byte": sd,
                "paired_seed_t95_bits_per_byte": [effect - half_width, effect + half_width],
                "paired_document_pooled_95_bits_per_byte": pooled_interval,
                "by_seed": {str(seed): {"nll_sum_delta": delta, "target_bytes": total,
                                         "bits_per_byte_gain": seed_bpb,
                                         "paired_document_95_bits_per_byte": ci}
                            for seed, delta, seed_bpb, ci in zip(seeds, delta_total, effect_by_seed,
                                                                 seed_intervals, strict=True)}
            }
            if name in PAIRS:
                control = PAIRS[name][1]
                contrasts[name]["relative_bits_per_byte_reduction"] = effect / points[control]["bits_per_byte"]
        summary[anchor] = {"arms": points, "quality_contrasts": contrasts}
    return {"documents": len(keys), "target_bytes_per_seed_per_arm": total, "anchors": summary}
