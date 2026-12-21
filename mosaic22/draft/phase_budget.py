"""Conservative decomposition for the paired open D early admission."""
from math import isfinite


def project(row, required_tokens):
    """Estimate a full pair from measured decode only, retaining measured TTFT."""
    budget = row["phase_budget"]
    n = budget["observed_decode_steps"]
    predicted_steps = required_tokens - 1
    if type(n) is not int or n != row["tokens"] - 1 or not 1 <= n <= predicted_steps:
        raise ValueError("Phase observation does not match the output count")
    observed = budget["observed_decode_s"]
    ttft = budget["measured_ttft_s"]
    warmup = budget["warmup_s"]
    wall = max(row["wall_s"], row["elapsed_s"])
    if not all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in (observed, ttft, warmup, wall)):
        raise ValueError("Invalid phase timing")
    if observed <= 0 or observed > wall or observed + ttft + warmup > wall + 0.001:
        raise ValueError("Incompatible phase timings")
    fixed = max(wall - observed, ttft + warmup)
    return fixed + observed * predicted_steps / n
