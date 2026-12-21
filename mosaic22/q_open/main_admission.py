"""Plan matched quality panels from independently signed open numeric summaries."""
import argparse
from datetime import datetime
import hashlib
import json
from math import isfinite, sqrt
from pathlib import Path
import re
from statistics import NormalDist, mean


SHA = re.compile(r"[0-9a-f]{64}")


def read(path, expected=None):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"{path.name} SHA256 mismatch")
    return json.loads(raw), actual


def require(ok, label):
    if not ok:
        raise ValueError(label)


def wall(case):
    values = (case["elapsed_s"], case["wall_s"])
    require(all(isfinite(t) and t > 0 for t in values), "Invalid open generation timing")
    return max(values)


def verify_case(case, score, cap, eos_ids, config):
    key = case["case_id"]
    require(case["input_sha256"] == config["open_prompt_token_sha256"][key], "Open prompt binding changed")
    require(case["case_sha256"] == score["receipt_sha256"] and SHA.fullmatch(case["case_sha256"])
            and case["stop"] == score["stop"] and case["tokens"] == score["tokens"]
            and case["elapsed_s"] == score["elapsed_s"] and case["wall_s"] == score["wall_s"],
            "Independent scoring and numeric timing receipt differ")
    stop = case["stop"]
    timeout = config["budget"]["per_case_cap_s"]
    guarded_wall = wall(case)
    require(stop in {"eos", "token_limit", "timeout"}, "Capped short or unsupported quality outcome")
    if stop == "timeout":
        require(not score["completed"] and "strict" not in score, "Timeout counted as content quality")
        return {"case_id": key, "stop": stop, "completed": False, "wall_s": guarded_wall}
    token_count = case["tokens"]
    require(score["completed"] is True and guarded_wall < timeout and type(token_count) is int
            and 0 < token_count <= cap and case["output_token_sha256"] == score["output_token_sha256"]
            and SHA.fullmatch(case["output_token_sha256"]), "Invalid completed quality receipt")
    require(case["terminal_eos_id"] == score["terminal_eos_id"]
            and (case["terminal_eos_id"] in eos_ids if stop == "eos"
                 else case["terminal_eos_id"] is None and token_count == cap), "EOS or cap evidence differs")
    ttft, decode = case["ttft_s"], case["decode_s"]
    require(isfinite(ttft) and isfinite(decode) and ttft > 0 and decode >= 0
            and abs(ttft + decode - score["response_s"]) <= .00001
            and score["response_s"] <= guarded_wall + .02, "Generation timing does not bind to scored answer")
    require(type(score["strict"]) is bool and type(score["empty"]) is bool and not (score["strict"] and score["empty"]),
            "Invalid independent strict score")
    return {"case_id": key, "stop": stop, "tokens": token_count, "completed": True, "wall_s": guarded_wall,
            "ttft_s": ttft, "decode_s": decode, "strict": score["strict"], "empty": score["empty"],
            "response_s": score["response_s"]}


def load_profiles(timing, scored, mirror, config):
    require(timing["stage"] == "pilot" and timing["short_counted_as_quality"] is False,
            "Use the full open pilot only")
    scores = {(r["arm"], r["case_id"]): r for r in scored["rows"]}
    require(len(scores) == len(scored["rows"]), "Duplicate independent score")
    known = {(arm, domain) for domain, arms in config["domain_arm_order"].items() for arm in arms}
    require(set(timing["arms"]) <= {f"{arm}-{domain}" for arm, domain in known}, "Unknown open profile")
    profiles = {}
    seen = set()
    for arm, domain in sorted(known):
        name = f"{arm}-{domain}"
        record = timing["arms"].get(name)
        if record is None or record["status"] == "unavailable":
            profiles[arm, domain] = {"ready": False, "reason": "missing_open_profile", "cases": []}
            continue
        package = f"Q-open-{name}-pilot"
        independent = scored["packages"].get(package)
        require(record["stage"] == "pilot" and independent is not None
                and independent["plan"] == record["plan_sha256"]
                and independent["terminal"] == record["terminal_sha256"]
                and independent["status"] == record["status"], "Open profile lacks independent approval")
        folder = mirror / name
        terminal, terminal_sha = read(folder / "terminal.json", record["terminal_sha256"])
        require(terminal["stage"] == "pilot" and terminal["package_id"] == package
                and terminal["timeout_s"] == config["budget"]["per_case_cap_s"]
                and terminal["status"] == record["status"] and terminal["plan_sha256"] == record["plan_sha256"]
                and terminal["missing"] == record["missing"] and terminal["timeouts"] == record["timeouts"]
                and terminal["protocol_sha256"] == config["base_protocol_sha256"]
                and terminal["mode"] == "generation" and terminal["required_tokens"] == config["domain_ordered_caps"][domain],
                "Open terminal profile changed")
        got = record["cases"]
        expected = sorted(key for key in config["open_prompt_token_sha256"] if key.startswith(f"open-{domain}-"))
        require(len(expected) == config["budget"]["pilot_per_arm_domain"] and
                [c["case_id"] for c in got] + record["missing"] == expected and
                [c["case_sha256"] for c in got] == terminal["receipts"], "Open family order or receipt chain changed")
        counter = []
        for case in got:
            key = arm, case["case_id"]
            require(key in scores, "No independent score for open receipt")
            counter.append(verify_case(case, scores[key], config["domain_ordered_caps"][domain], set(config["eos_ids"]), config))
            seen.add(key)
        require([c["case_id"] for c in counter if c["stop"] == "timeout"] == record["timeouts"],
                "Timeout census differs")
        completed = [r for r in counter if r["completed"]]
        profile = {"cases": counter, "ready": False, "reason": "incomplete_open_generation",
                   "terminal_sha256": terminal_sha, "plan_sha256": terminal["plan_sha256"],
                   "profile_sha256": terminal["profile_sha256"], "missing": record["missing"],
                   "eos": sum(r["stop"] == "eos" for r in completed),
                   "token_limit": sum(r["stop"] == "token_limit" for r in completed),
                   "empty": sum(r["empty"] for r in completed), "timeouts": len(record["timeouts"]),
                   "complete": len(completed), "expected": len(expected),
                   "observed_completion_fraction": len(completed) / len(expected),
                   "time_to_strict_open_s": [r["response_s"] for r in completed if r["strict"]]}
        if record["status"] != "complete" or len(completed) != len(expected):
            profiles[arm, domain] = profile
            continue
        owner, owner_sha = read(folder / "owner.json")
        worker, worker_sha = read(folder / "worker.json")
        startup = worker["startup_wall_s"]
        require(owner["plan_sha256"] == terminal["plan_sha256"] and isfinite(startup) and startup > 0,
                "Startup observation lacks the open pilot owner binding")
        limit = config["budget"]["per_generation_startup_cap_s"]
        timeout = config["budget"]["per_case_cap_s"]
        margin = config["budget"]["time_margin"]
        case_reserve = margin * max(r["wall_s"] for r in completed)
        startup_reserve = margin * startup
        step_times = [r["decode_s"] / (r["tokens"] - 1) for r in completed if r["tokens"] > 1 and r["decode_s"] > 0]
        stress = margin * (max(r["ttft_s"] for r in completed) +
                           max(step_times) * (config["domain_ordered_caps"][domain] - 1)) if step_times else None
        allow = case_reserve <= timeout and startup_reserve <= limit
        profiles[arm, domain] = {**profile, "ready": allow,
                                 "reason": None if allow else "margin_exceeds_sealed_cap",
                                 "worker_sha256": worker_sha, "owner_sha256": owner_sha,
                                 "observed_startup_s": startup, "startup_with_margin_s": startup_reserve,
                                 "guarded_case_s": case_reserve, "full_token_cap_stress_s": stress}
    require(scores.keys() == seen, "Unexpected scored case outside the verified pilot receipts")
    return profiles


def power_for(n, delta, discordance, alpha=.05):
    if n <= 0 or not 0 < delta <= discordance <= 1:
        return None
    std = sqrt((discordance - delta ** 2) / n)
    normal = NormalDist()
    limit = normal.inv_cdf(1 - alpha / 2)
    return 1 - normal.cdf(limit - delta / std) + normal.cdf(-limit - delta / std)


def power(profiles, n, config):
    deltas_by_domain = {}
    for domain in config["domain_ordered_caps"]:
        a = {r["case_id"]: r["strict"] for r in profiles["shared2001", domain]["cases"] if r["completed"]}
        b = {r["case_id"]: r["strict"] for r in profiles["dp6", domain]["cases"] if r["completed"]}
        deltas_by_domain[domain] = [int(a[key]) - int(b[key]) for key in sorted(a.keys() & b.keys())]
    flat = [value for entries in deltas_by_domain.values() for value in entries]
    observed_discordance = mean(abs(x) for x in flat) if flat else None
    table = []
    for delta in config["power"]["alternatives"]:
        for name, discordance in [(str(p), p) for p in config["power"]["discordance"]] + [("open_pooled", observed_discordance)]:
            if discordance is None:
                continue
            table.append({"true_abs_accuracy_difference": delta, "scenario": name,
                          "discordance": discordance, "per_domain": power_for(n, delta, discordance),
                          "equal_weight_macro": power_for(n * len(deltas_by_domain), delta, discordance)})
    return {"pilot_strict_deltas_by_domain": deltas_by_domain, "open_pooled_discordance": observed_discordance,
            "normal_approximation_at_planned_pairs": table, "limitation": config["power"]["method"]}


def size(profiles, remaining_gpu_s, nll_reserve_s, now, config):
    require(all(isfinite(t) and t >= 0 for t in (remaining_gpu_s, nll_reserve_s)) and now.utcoffset() is not None,
            "Invalid exclusive allowance or cutoff clock")
    budget = config["budget"]
    deadline = datetime.fromisoformat(budget["watchdog_cutoff_utc"].replace("Z", "+00:00"))
    remaining_deadline = max((deadline - now).total_seconds(), 0)
    available = min(remaining_gpu_s, remaining_deadline)
    sequence = [(arm, domain) for domain, arms in config["domain_arm_order"].items() for arm in arms]
    require(set(sequence) == set(profiles), "Incomplete matched profile census")
    ready = all(profiles[p]["ready"] for p in sequence)
    startup = budget["per_generation_startup_cap_s"]
    case_cap = budget["per_case_cap_s"]
    table = []
    for n in range(1, budget["family_cap_per_domain"] + 1):
        estimates = [
            startup + case_cap + (n - 1) * profiles[key]["guarded_case_s"] for key in sequence
        ] if ready else None
        eta = sum(estimates) + startup + nll_reserve_s if ready else None
        table.append({"families_per_domain": n, "model_requests": n * len(sequence),
                      "eta_s": eta, "fits": eta is not None and eta <= available})
    chosen = max((row["families_per_domain"] for row in table if row["fits"]), default=0)
    profile_summaries = {f"{arm}-{domain}": profiles[arm, domain] for arm, domain in sequence}
    return {
        "id": config["id"], "status": "eligible_pending_M" if chosen else "open_only",
        "implicit_authorization": False, "families_per_domain": chosen, "available_s": available,
        "as_of_utc": now.isoformat(), "exclusive_allocation_s": remaining_gpu_s, "seconds_before_cutoff": remaining_deadline,
        "separate_nll_reserve_s": nll_reserve_s, "technical_recovery_startup_reserve_s": startup,
        "closed_request_commitment": config["sealed_requests_commitment_sha256"],
        "closed_label_commitment": config["sealed_labels_commitment_sha256"],
        "profiles_in_order": [f"{arm}-{domain}" for arm, domain in sequence],
        "profiles": profile_summaries, "candidates": table, "power": power(profiles, chosen, config),
        "data_release": config["data_release"], "stop": config["stop"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("admission", "base-protocol", "open-protocol", "quality-lock", "timing-summary", "scored-summary",
                 "open-mirror"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("timing-summary-sha256", "scored-summary-sha256", "as-of-utc"):
        parser.add_argument("--" + name, required=True)
    for name in ("remaining-gpu-s", "nll-reserve-s"):
        parser.add_argument("--" + name, required=True, type=float)
    args = parser.parse_args()
    config, lock_sha = read(args.admission)
    read(args.base_protocol, config["base_protocol_sha256"])
    read(args.open_protocol, config["q_open_protocol_sha256"])
    lock, sources_sha = read(args.quality_lock, config["independent_quality_lock_sha256"])
    require(lock["scorer_sha256"] == config["scorer_sha256"]
            and lock["sealed"]["requests.jsonl"] == config["sealed_requests_commitment_sha256"]
            and lock["sealed"]["labels.jsonl"] == config["sealed_labels_commitment_sha256"],
            "Independent scoring commitment changed")
    timing, timing_sha = read(args.timing_summary, args.timing_summary_sha256)
    scored, scored_sha = read(args.scored_summary, args.scored_summary_sha256)
    profiles = load_profiles(timing, scored, args.open_mirror, config)
    result = size(profiles, args.remaining_gpu_s, args.nll_reserve_s,
                  datetime.fromisoformat(args.as_of_utc.replace("Z", "+00:00")), config)
    result.update(admission_sha256=lock_sha, quality_lock_sha256=sources_sha,
                  timing_summary_sha256=timing_sha, independent_scored_summary_sha256=scored_sha)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
