"""Admission and breakers for immutable generation profiles.

Supersedes context/files/series_guard.py (SHA256
a217a195c418d3af14730b2fb4660f38431a84f3d53575458dd6b3885aa1256a).
All times are seconds. Worker elapsed time excludes process/model setup.
"""
import math

COMPLETE = frozenset({"fixed", "eos", "token_limit"})
PHASES = frozenset({"paired_decode_v1", "batch_decode_v1"})
D_ARM_TIMEOUT_S = 85
D_PAIR_TIMEOUT_S = 180


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _budget(required_tokens, timeout_s, remaining_s, tasks, fixed_s):
    if (type(required_tokens) is not int or required_tokens <= 0
            or type(tasks) is not int or tasks <= 0
            or not _positive(timeout_s) or not _positive(remaining_s)
            or not (type(fixed_s) in (float, int) and fixed_s == 0
                    or _positive(fixed_s))):
        raise ValueError("Invalid budget")


def _timing(row):
    tokens, elapsed = row.get("tokens"), row.get("elapsed_s")
    if type(tokens) is not int or tokens <= 0 or not _positive(elapsed):
        raise RuntimeError("Missing or invalid timing or token count")
    return tokens, elapsed


def check_b_arms(row, *, required_tokens, arm_timeout_s, margin=1):
    """Reject an ABBA envelope if any individual arm cannot fit its own cap."""
    tokens, elapsed = _timing(row)
    observed = row.get("observed_arms", [])
    names = tuple(arm.get("arm") for arm in observed)
    valid_orders = (("target", "fused", "fused", "target"), ("fused", "target", "target", "fused"))
    if names not in valid_orders or not _positive(arm_timeout_s):
        raise RuntimeError("Invalid B per-arm receipt or timeout")
    actual_wall = []
    projected = []
    for arm in observed:
        steps = arm.get("decoded_tokens")
        decode, first, wall = (arm.get(key) for key in ("decode_s", "ttft_s", "wall_s"))
        zero_eos = row["stop"] == "eos" and tokens == 1
        if (type(steps) is not int or steps < int(not zero_eos) or steps != tokens - 1
                or not ((_nonnegative(decode) if zero_eos else _positive(decode))
                        and _positive(first) and _positive(wall))
                or decode + first > wall + 0.02 or arm.get("stop") not in {"fixed", "eos"}):
            raise RuntimeError("Invalid B per-arm timing or greedy length")
        actual_wall.append(wall)
        extra = 0 if row["stop"] == "eos" else max(0, required_tokens - tokens) * decode / steps
        projected.append(margin * (wall + extra))
    if sum(actual_wall) > elapsed + 0.02:
        raise RuntimeError("B per-arm measurements exceed actual ABBA elapsed time")
    if max(projected) > arm_timeout_s:
        raise RuntimeError(f"B per-arm bound {max(projected):.3f}s exceeds {arm_timeout_s}s")
    return projected


def early_reject(row, *, required_tokens, timeout_s, remaining_s, tasks, fixed_s=0,
                 phase_bind=None, arm_timeout_s=None):
    """Stop as soon as the observed short run rules out the planned workload."""
    _budget(required_tokens, timeout_s, remaining_s, tasks, fixed_s)
    tokens, elapsed = _timing(row)
    if row.get("stop") not in COMPLETE | {"pilot_cap"} or elapsed >= timeout_s:
        raise RuntimeError("Short run did not complete inside the task limit")
    projected = elapsed
    if arm_timeout_s is not None:
        check_b_arms(row, required_tokens=required_tokens, arm_timeout_s=arm_timeout_s)
    if phase_bind in PHASES:
        phase = row.get("phase_budget", {})
        steps = phase.get("observed_decode_steps")
        decode = phase.get("observed_decode_s")
        first = phase.get("measured_ttft_s")
        warmup = phase.get("warmup_s")
        zero_eos = phase_bind == "batch_decode_v1" and row["stop"] == "eos" and tokens == 1
        if (type(steps) is not int or steps < int(not zero_eos) or steps != tokens - 1
                or not (_nonnegative(decode) if zero_eos else _positive(decode))
                or decode > elapsed or not _positive(first) or not _nonnegative(warmup)
                or first + warmup + decode > elapsed + 0.02):
            raise RuntimeError("Invalid paired phase timings")
        if row["stop"] != "eos" and tokens < required_tokens:
            fixed = max(first + warmup, elapsed - decode)
            projected = fixed + decode * (required_tokens - 1) / steps
        if phase_bind == "paired_decode_v1":
            predictions = []
            for arm in (row.get("reference", {}), row):
                first, step_time = arm.get("ttft_s"), arm.get("decode_s")
                if (arm.get("decoded_tokens") != steps or not _positive(first)
                        or not _positive(step_time)):
                    raise RuntimeError("Invalid D per-arm timings")
                scale = (required_tokens - 1) / steps if row["stop"] != "eos" else 1
                predictions.append(first + step_time * scale)
            if any(value >= D_ARM_TIMEOUT_S for value in predictions):
                raise RuntimeError(f"D per-arm projection {predictions} exceeds the 85s limit")
            if projected >= D_PAIR_TIMEOUT_S:
                raise RuntimeError(f"D pair projection {projected:.3f}s exceeds the 180s limit")
    elif phase_bind is not None:
        raise ValueError("Invalid phase binding")
    elif row["stop"] != "eos" and tokens < required_tokens:
        ttft = row.get("ttft_s")
        best_step = row.get("best_step_s")
        mean_step = elapsed / tokens
        if _positive(ttft) and ttft < elapsed and tokens > 1:
            mean_step = (elapsed - ttft) / (tokens - 1)
        if _positive(best_step):
            mean_step = min(best_step, mean_step)
        projected += (required_tokens - tokens) * mean_step
    eta = fixed_s + tasks * projected
    if projected >= timeout_s or eta > remaining_s:
        raise RuntimeError(f"Optimistic ETA {eta:.3f}s exceeds a task or series limit")
    return eta


def admit(pilots, *, required_tokens, timeout_s, remaining_s, tasks, fixed_s=0, arm_timeout_s=None):
    """Authorize a workload using 3–6 complete open examples and a P95 margin."""
    _budget(required_tokens, timeout_s, remaining_s, tasks, fixed_s)
    if not 3 <= len(pilots) <= 6:
        raise RuntimeError("Need 3–6 representative open full requests")
    times = []
    for row in pilots:
        if row.get("stop") not in COMPLETE:
            raise RuntimeError("Incomplete pilot")
        tokens, elapsed = _timing(row)
        if elapsed >= timeout_s:
            raise RuntimeError("Full pilot reached the time limit")
        if row["stop"] != "eos" and tokens != required_tokens:
            raise RuntimeError("Pilot does not match the fixed length")
        if row["stop"] == "eos" and tokens > required_tokens:
            raise RuntimeError("Pilot EOS falls outside the generation limit")
        if arm_timeout_s is not None:
            check_b_arms(row, required_tokens=required_tokens, arm_timeout_s=arm_timeout_s, margin=1.25)
        times.append(elapsed)
    # Nearest-rank P95 is the maximum for 3–6 samples.
    upper = 1.25 * max(times)
    if upper > timeout_s:
        raise RuntimeError("P95 with margin exceeds the task limit")
    eta = fixed_s + tasks * upper
    if eta > remaining_s:
        raise RuntimeError("P95 with margin exceeds the remaining series budget")
    return eta


def check_live(rows, *, require_match=False):
    """Check committed history immediately before dispatch and after each row."""
    for row in rows:
        stop = row.get("stop")
        if stop not in COMPLETE | {"timeout", "pilot_cap"}:
            raise RuntimeError(f"Unexpected stop {stop!r}")
        if stop != "timeout":
            _timing(row)
            if require_match and row.get("token_match") is not True:
                raise RuntimeError("Token correspondence unverified")
    if sum(row.get("stop") == "timeout" for row in rows[-10:]) >= 2:
        raise RuntimeError("Timeout circuit breaker: 2 in the last 10")
