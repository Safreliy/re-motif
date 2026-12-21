"""B-only independent source count and nested pilot-resampled power."""
import argparse
import hashlib
import json
from itertools import chain
from math import isfinite, log
from pathlib import Path
from statistics import median

import numpy as np

from mosaic22.b_confirm.preflight import check, compact

CONTEXTS = (256, 2048, 8192)


def receipts(terminal):
    raw = terminal.read_bytes()
    receipt = json.loads(raw)
    if receipt["status"] != "complete" or receipt["stage"] != "pilot":
        raise ValueError(f"{terminal.name} is not a complete open pilot")
    cases = []
    for i, expected in enumerate(receipt["receipts"]):
        data = (terminal.parent / f"case-{i:05d}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Open pilot receipt bytes changed")
        cases.append(json.loads(data)["row"])
    startup_raw = (terminal.parent / "worker.json").read_bytes()
    startup = json.loads(startup_raw)["startup_wall_s"]
    if not isfinite(startup) or startup <= 0:
        raise ValueError("Missing pilot queue startup time")
    return cases, hashlib.sha256(raw).hexdigest(), startup, hashlib.sha256(startup_raw).hexdigest()


def log_effect(row):
    trials = row["observed_arms"]
    if len(trials) != 4 or [a["arm"] for a in trials] not in (
        ["target", "fused", "fused", "target"], ["fused", "target", "target", "fused"]
    ):
        raise ValueError("ABBA ordering changed")
    ratios = []
    for a, b in zip(trials[::2], trials[1::2], strict=True):
        target, candidate = (a, b) if a["arm"] == "target" else (b, a)
        ratios.append(log(target["decode_s"] / candidate["decode_s"]))
    return sum(ratios) / 2


def centered_log_contrast(counts, effects, size):
    """Center counts exactly before floating-point arithmetic at the 10% boundary."""
    origin_relative = effects - effects[0]
    weights = len(effects) * counts - size
    return (weights * origin_relative).sum(axis=-1) / (len(effects) * size)


def power(rows, spent_s, available_s, setup_s, starts_by_context, envelope, eos_verified, eos_sha):
    if not all(isfinite(x) and x >= 0 for x in (spent_s, available_s, setup_s)):
        raise ValueError("Operator available B allocation and remaining setup must be valid")
    if (spent_s + available_s > envelope["admission"]["max_total_gpu_seconds"]
            or set(starts_by_context) != set(CONTEXTS) or setup_s >= available_s):
        raise ValueError("Reserved A/B budget or one-startup-per-block accounting is invalid")
    lookup = {int(r["context"]): r for r in envelope["fixed"]["profile"]}
    grouped = {size: {} for size in CONTEXTS}
    for row in rows:
        ctx, source = row["context_tokens"], row["source"]
        if row["stage"] != "pilot" or row["test_mode"] != "fixed" or source in grouped[ctx]:
            raise ValueError("Only one open full fixed ABBA per source and context is admissible")
        grouped[ctx][source] = row
    sources = set(grouped[256])
    if sources != {entry["id"] for entry in envelope["fixed"]["pilot_sources"]}:
        raise ValueError("Incomplete frozen open B pilot block")
    by_context = {}
    total_per_source = 0.0
    for ctx, cases in grouped.items():
        if set(cases) != sources:
            raise ValueError("Pilot sources missing on another context")
        profile = lookup[ctx]
        budget = check([compact(x) for x in cases.values()], "main", envelope["fixed"]["steps"] + 1,
                       profile["arm_timeout_s"], profile["case_timeout_s"])
        controls = [a["ttft_s"] for row in cases.values() for a in row["observed_arms"] if a["arm"] == "target"]
        fused = [a["ttft_s"] for row in cases.values() for a in row["observed_arms"] if a["arm"] == "fused"]
        by_context[ctx] = {**budget, "p50_ttft_ratio": median(fused) / median(controls),
                           "p95_ttft_ratio": float(np.quantile(fused, .95) / np.quantile(controls, .95))}
        setup_samples = [*starts_by_context[ctx], *(r["assembly_s"] + r["jit_s"] for r in cases.values())]
        if not setup_samples or not all(isfinite(x) and x > 0 for x in setup_samples):
            raise ValueError("Missing actual startup samples from the pilot")
        guarded_startup = 1.25 * max(setup_samples)
        by_context[ctx]["startup_samples_s"] = setup_samples
        by_context[ctx]["startup_with_margin_s"] = guarded_startup
        total_per_source += budget["worst_abba_s"] + guarded_startup

    effects = np.array([sum(log_effect(grouped[ctx][source]) for ctx in CONTEXTS) / len(CONTEXTS)
                        for source in sorted(sources)], dtype=np.float64)
    hypothesis_lift = log(1.10)
    rng = np.random.default_rng(220223)
    alternatives = []
    for n in range(6, 13):
        draws = rng.multinomial(n, [1 / len(effects)] * len(effects), size=10000)
        cells, counts = np.unique(draws, axis=0, return_counts=True)
        detectable = success = 0
        for counts_by_source, weight in zip(cells, counts, strict=True):
            empirical = counts_by_source / n
            inner = rng.multinomial(n, empirical, size=10000)
            resampled = hypothesis_lift + centered_log_contrast(inner, effects, n)
            if float(np.quantile(resampled, .025)) > 0:
                detectable += int(weight)
                if float(centered_log_contrast(counts_by_source, effects, n)) >= 0:
                    success += int(weight)
        eta = setup_s + n * total_per_source
        alternatives.append({"sources": n, "eta_s": eta, "fits": eta <= available_s,
                             "detection_power": detectable / 10000, "joint_throughput_power": success / 10000})
    affordable = [item["sources"] for item in alternatives if item["fits"]]
    selected = affordable[-1] if affordable and eos_verified else 0
    return {"id": "B-FUSED-CONF-01-size", "status": "eligible" if selected else "insufficient",
            "selected_sources": selected, "open_sources": sorted(sources), "eta_by_context": by_context,
            "source_effects_log": effects.tolist(), "per_source_reserved_s": total_per_source,
            "spent_b_allocation_s": spent_s, "available_b_allocation_s": available_s,
            "setup_s": setup_s,
            "eos_verified": eos_verified,
            "eos_terminal_sha256": eos_sha, "by_size": alternatives,
            "limitations": "Pilot-resampled clustered power for fixed decode conditional on exactness and TTFT gates."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-protocol", type=Path, required=True)
    parser.add_argument("--fixed-pilot-terminal", type=Path, nargs=3, required=True)
    parser.add_argument("--eos-pilot-terminal", type=Path, required=True)
    parser.add_argument("--available-b-allocation-s", type=float, required=True)
    parser.add_argument("--spent-b-allocation-s", type=float, required=True)
    parser.add_argument("--setup-s", type=float, required=True)
    args = parser.parse_args()
    raw = args.b_protocol.read_bytes()
    config = json.loads(raw)
    fixed_seals = [receipts(path) for path in args.fixed_pilot_terminal]
    cases = list(chain.from_iterable(pair[0] for pair in fixed_seals))
    eos_cases, eos_sha, _, _ = receipts(args.eos_pilot_terminal)
    expected_eos = set(config["real_eos"]["source_ids"])
    if (len(eos_cases) != len(expected_eos) or {row["source"] for row in eos_cases} != expected_eos
            or any(row["stage"] != "pilot" or row["test_mode"] != "real_eos"
                   or not row["token_match"] or row["stop"] not in {"eos", "token_limit"}
                   for row in eos_cases)):
        raise ValueError("Incomplete separate EOS panel")
    eos_verified = any(row["observed_real_eos"] and row["stop"] == "eos" for row in eos_cases)
    startup_profiles = {group[0]["context_tokens"]: [startup] for group, _, startup, _ in fixed_seals}
    result = power(cases, args.spent_b_allocation_s, args.available_b_allocation_s, args.setup_s,
                   startup_profiles, config, eos_verified, eos_sha)
    result["fixed_terminal_sha256"] = [digest for _, digest, _, _ in fixed_seals]
    result["fixed_worker_sha256"] = [digest for _, _, _, digest in fixed_seals]
    result["b_protocol_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
