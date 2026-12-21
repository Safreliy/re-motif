"""Pure B per-arm preflight, shared by plan construction and worker startup."""
from math import isfinite


def positive(value):
    return type(value) in (float, int) and isfinite(value) and value > 0


def compact(row):
    observations = row.get("observed_arms", [])
    if not row.get("token_match") or len(observations) != 4:
        raise ValueError("Incomplete or inexact B predecessor")
    return {
        "stop": row["stop"], "wall_s": max(row.get("wall_s", 0), row["elapsed_s"]),
        "observed_real_eos": row["observed_real_eos"], "tokens": row["tokens"],
        "observed_arms": [{k: arm[k] for k in ("arm", "wall_s", "decode_s", "decoded_tokens")}
                          for arm in observations],
    }


def check(records, stage, max_output_tokens, arm_cap, case_cap):
    if stage not in {"pilot", "main"}:
        raise ValueError("Unexpected B admission stage")
    if (stage == "pilot" and len(records) != 1) or (stage == "main" and not 3 <= len(records) <= 6):
        raise ValueError("Wrong number of B predecessor cases")
    case_times, arm_times = [], []
    for row in records:
        if not positive(row["wall_s"]) or len(row["observed_arms"]) != 4:
            raise ValueError("Missing complete ABBA timing")
        if sorted(arm["arm"] for arm in row["observed_arms"]) != ["fused", "fused", "target", "target"]:
            raise ValueError("Unbalanced predecessor")
        if stage == "main" and (row["stop"] != "fixed" or row["tokens"] != max_output_tokens):
            raise ValueError("Full fixed predecessors required for the fixed confirmation")
        if stage == "pilot" and row["stop"] not in {"fixed", "pilot_cap", "eos"}:
            raise ValueError("Incomplete short B predecessor")
        scaled_times = []
        scales = []
        for arm in row["observed_arms"]:
            observed = arm["decoded_tokens"]
            wall = arm["wall_s"]
            decoded = arm["decode_s"]
            if (not positive(wall) or not positive(decoded) or decoded > wall + 0.02 or type(observed) is not int
                    or observed != row["tokens"] - 1 or observed > max_output_tokens - 1):
                raise ValueError("Invalid B per-arm timing")
            if stage == "pilot" and not row["observed_real_eos"] and observed <= 0:
                raise ValueError("Short case did not measure any decode steps")
            expansion = ((max_output_tokens - 1) / observed
                         if stage == "pilot" and not row["observed_real_eos"] else 1.0)
            scaled_times.append(max(0, wall - decoded) + decoded * expansion)
            scales.append(wall)
        if sum(scales) > row["wall_s"] + 0.02:
            raise ValueError("B per-arm measurements exceed actual ABBA wall")
        extra = max(0, row["wall_s"] - sum(scales))
        case_times.append(extra + sum(scaled_times))
        arm_times.extend(scaled_times)
    margin = 1.25 if stage == "main" else 1.0
    worst_arm = margin * max(arm_times)
    worst_case = margin * max(case_times)
    if worst_arm > arm_cap or worst_case > case_cap:
        raise ValueError(f"B ETA refusal: worst arm {worst_arm:.3f}s/{arm_cap}s, ABBA {worst_case:.3f}s/{case_cap}s")
    return {"worst_arm_s": worst_arm, "worst_abba_s": worst_case, "margin": margin}


def verify_case_admission(case, required_tokens):
    """Recheck the sealed branch evidence at delivery or after restart."""
    computed = check(case["admission_evidence"], case["stage"], required_tokens,
                     case["arm_timeout_s"], case["case_timeout_s"])
    if computed != case["admission_budget"]:
        raise ValueError("B per-arm admission budget differs on startup or resume")
    return computed
