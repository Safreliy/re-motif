"""Estimate size, ETA and prospective power using open timing pilot only."""
import argparse
import json
from math import exp, isfinite, log
from pathlib import Path
import random
from statistics import mean

CONTEXTS = (256, 2048, 8192)


def plan(rows, available_s, setup_s):
    if not isfinite(available_s) or not isfinite(setup_s) or not 0 <= setup_s < available_s:
        raise ValueError("Invalid resource budget")
    by_context = {c: [] for c in CONTEXTS}
    families = {}
    for pair in rows:
        c = pair["context"]
        source = pair["source"]
        if c not in by_context or source in {x["source"] for x in by_context[c]}:
            raise ValueError("Duplicate or unknown pilot pair")
        if pair["tokens_each"] != 129 or pair["token_match"] is not True:
            raise ValueError("Only complete matching pilot pairs are admissible")
        tps = pair["candidate_tps"] / pair["target_tps"]
        if tps <= 0 or not isfinite(tps) or not isfinite(pair["elapsed_s"]) or pair["elapsed_s"] <= 0:
            raise ValueError("Invalid pilot timing")
        by_context[c].append(pair)
        families.setdefault(source, {})[c] = log(tps)
    if any(not 3 <= len(pairs) <= 6 for pairs in by_context.values()):
        raise ValueError("Need three to six independent full-length pilot pairs per context")
    source_effect = [mean(data.values()) for data in families.values() if set(data) == set(CONTEXTS)]
    if len(source_effect) < 3:
        raise ValueError("Need matched pilot sources across all context lengths")

    # Twice each pair gives four ABBA executions. P95 for 3–6 open samples
    # uses their maximum and a 25% margin. Startup/parity preparation is extra.
    cost_per_source = 2 * 1.25 * sum(max(row["elapsed_s"] for row in rows) for rows in by_context.values())
    centered = [value - mean(source_effect) for value in source_effect]
    rng = random.Random(220223)
    true_log_gain = log(1.10)
    outcomes = []
    for n in range(6, 13):
        draws = sorted(mean(rng.choices(centered, k=n)) for _ in range(10000))
        lower_error = draws[249]
        detect = sum(true_log_gain + noise + lower_error > 0 for noise in draws)
        success = sum(true_log_gain + noise + lower_error > 0 and exp(true_log_gain + noise) >= 1.10
                      for noise in draws)
        eta = setup_s + n * cost_per_source
        outcomes.append({"complete_sources": n, "eta_s": eta, "fits": eta <= available_s,
                         "detection_power_lower_ci_gt_zero": detect / len(draws),
                         "joint_decode_power_including_ten_percent_estimate": success / len(draws)})
    affordable = [row for row in outcomes if row["fits"]]
    return {"selected_sources": affordable[-1]["complete_sources"] if affordable else 0,
            "method": "centered paired source effects; empirical pilot noise; fixed percentile planning approximation",
            "limits": "power excludes pass probability on exact EOS parity and TTFT gates",
            "n_pilot": len(source_effect), "setup_and_binding_s": setup_s,
            "available_s": available_s, "by_size": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-pairs", type=Path, required=True)
    parser.add_argument("--available-s", type=float, required=True)
    parser.add_argument("--setup-s", type=float, required=True)
    args = parser.parse_args()
    pairs = json.loads(args.pilot_pairs.read_bytes())
    print(json.dumps(plan(pairs, args.available_s, args.setup_s), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
