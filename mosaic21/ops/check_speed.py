"""Verify the frozen slot order, token binding, and timing rows for RUN-03."""
import argparse
import hashlib
import json
import math
from pathlib import Path


PACKAGE = "run03-speed"
CONTEXTS = (256, 2048, 8192)
STEPS = 256
EOS = frozenset((248044, 248046))
MARKERS = ("warmup", "speed_row", "real_generation")


def checked_plan(path):
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan["lengths"] != list(CONTEXTS) or plan["fixed_decode_steps"] != STEPS:
        raise ValueError("unexpected speed workload")
    if len(plan["per_prefix"]) != 3 or len({p["source_sha256"] for p in plan["per_prefix"]}) != 3:
        raise ValueError("expected three distinct sources")
    expected = []
    for prefix, row in enumerate(plan["per_prefix"]):
        arms = ["shared2001", "dp6", "dp6", "shared2001"]
        if prefix % 2:
            arms = ["dp6", "shared2001", "shared2001", "dp6"]
        if row["arms"] != arms:
            raise ValueError("slot order differs from frozen ABBA/BAAB")
        for slot, arm in enumerate(arms):
            expected.append((f"p{prefix}-s{slot}-{arm}", row, slot, arm))
    return hashlib.sha256(raw).hexdigest(), expected


def check_slot(snapshot, receipt, row, slot, arm, plan_sha):
    attempt = Path(receipt["attempt"])
    if (attempt.is_absolute() or ".." in attempt.parts or
            attempt.parts[:2] != ("results", PACKAGE)):
        raise ValueError("invalid attempt path")
    [journal] = list((snapshot / attempt / "output").glob("events-*.jsonl"))
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    if events[-1]["event"] != "done":
        raise ValueError("successful slot missing final event")
    marks = [record for record in events if record["event"] in MARKERS]
    expected = [(tag, n) for n in CONTEXTS for tag in MARKERS]
    if [(record["event"], record["prefix"]["context"]) for record in marks] != expected:
        raise ValueError("missing or reordered warmup, fixed, or EOS rows")
    for record in marks:
        p = record["prefix"]
        n = p["context"]
        if (p["id"], p["group"], p["source_sha256"], p["slot"], p["arm"], p["plan_sha256"],
            p["token_sha256"]) != (row["id"], row["group"], row["source_sha256"], slot, arm,
                                   plan_sha, row["length_token_sha256"][str(n)]):
            raise ValueError("prefix/slot binding does not match the CPU plan")
        m = record["metrics"]
        if record["event"] == "speed_row":
            if (len(m["step_ms"]) != STEPS or len(m["tokens"]) != STEPS+1
                    or any(not math.isfinite(step) or step < 0 for step in m["step_ms"])
                    or not 0 <= m["prefill_s"] <= m["ttft_s"]
                    or not 0 <= m["p50_step_ms"] <= m["p95_step_ms"]
                    or not math.isclose(m["decode_tps"]*m["decode_s"], STEPS, rel_tol=1e-8)):
                raise ValueError("invalid fixed decode timings or token count")
        elif record["event"] == "real_generation" and (
                m["status"] != "ok" or m["stop"] not in {"eos", "token_limit"}
                or not 1 <= len(m["output_ids"]) <= STEPS
                or (m["stop"] == "eos" and m["output_ids"][-1] not in EOS)
                or (m["stop"] == "token_limit" and len(m["output_ids"]) != STEPS)):
            raise ValueError("unexpected separate EOS generation")
    return dict(job=attempt.parts[2], rc=receipt["rc"], contexts=3, fixed_steps=3*STEPS, eos_rows=3,
                journal_sha256=hashlib.sha256(journal.read_bytes()).hexdigest())


def check(snapshot, plan, allow_partial):
    plan_sha, expected = checked_plan(plan)
    results, failed = [], []
    for job, row, slot, arm in expected:
        path = snapshot / "queue" / PACKAGE / job / "receipt.json"
        if not path.is_file():
            continue
        receipt = json.loads(path.read_bytes())
        if receipt["rc"] != 0:
            failed.append(dict(job=job, rc=receipt["rc"]))
            continue
        results.append(check_slot(snapshot, receipt, row, slot, arm, plan_sha))
    if not allow_partial and (failed or len(results) != len(expected)):
        raise ValueError("ABBA package incomplete")
    return dict(plan_sha256=plan_sha, expected=len(expected), checked=len(results),
                failed=failed, slots=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--allow-partial", action="store_true")
    args = cli.parse_args()
    print(json.dumps(check(args.snapshot, args.plan, args.allow_partial), indent=2, sort_keys=True))
