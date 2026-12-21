"""Build the pre-opening runtime ledger from completed open GPU pilots."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


DEADLINE = datetime.fromisoformat("2026-12-21T16:10:33+00:00")
HARD_STOP = datetime.fromisoformat("2026-12-21T17:10:33+00:00")
RESERVE = 0.20
DOMAINS = {"sql": 128, "python": 64, "documents": 64}
PRIMARY = ("shared2001", "dp6")
ABLATIONS = ("frozen2001", "private2001", "owner2001")


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def p90(values):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * .9
    lo = int(rank)
    return ordered[lo] + (rank - lo) * (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo])


def read_receipt(snapshot, package, job):
    return json.loads((snapshot/"queue"/package/job/"receipt.json").read_bytes())


def dd5_rates(rows, prompts, receipt):
    by_domain = {domain: [] for domain in DOMAINS}
    for row in rows:
        by_domain[prompts[row["id"]]["domain"]].append(row["elapsed_s"])
    if any(not values for values in by_domain.values()):
        raise ValueError("missing open generation domain")
    sums = sum(sum(values) for values in by_domain.values())
    if receipt < sums:
        raise ValueError("measured generation exceeds job wall time")
    return dict(p90={domain:p90(values) for domain, values in by_domain.items()},
                max={domain:max(values) for domain, values in by_domain.items()},
                startup_and_io_seconds=receipt-sums)


def receipt_joblog(snapshot, receipt):
    return snapshot/receipt["attempt"]/"job.log"


def teacher_rates(snapshot, prompts):
    package = "run05-teacher"
    try:
        receipt = read_receipt(snapshot,package,"teacher")
        log_lines = receipt_joblog(snapshot,receipt).read_text(errors="replace").splitlines()
    except FileNotFoundError:
        return dict(open_pilot_complete=False,full_cap_fits_180_per_domain=False,
                    reason="teacher receipt or timing log unavailable")
    # JSON layer timings and telemetry are interleaved with small informational lines.
    events = []
    for line in log_lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row,dict):
            events.append(row)
    states = {}
    for file in (snapshot/"results"/package/"teacher").glob("task-*.progress.json"):
        row = json.loads(file.read_bytes())
        states[row["id"]] = row
    if receipt["rc"] != 0 or states.keys() != prompts.keys():
        return dict(open_pilot_complete=False,receipt_seconds=receipt["seconds"],
                    full_cap_fits_180_per_domain=False,
                    reason="teacher pilot did not complete all six checkpoints")
    times = {domain: [] for domain in DOMAINS}
    for key,row in states.items():
        n = len(row["output_ids"])
        if n and row["stop"] != "timeout":
            times[prompts[key]["domain"]].append(row["elapsed_s"]/n)
    full_cap = {domain:(p90(times[domain])*budget if times[domain] else None)
                for domain,budget in DOMAINS.items()}
    startup = {r["event"]:r["elapsed_s"] for r in events
               if r.get("event") in {"preflight","teacher_init","mixer_and_head_load"}}
    forward_load, forward_branches = [], []
    layer_load = layer_branches = 0.0
    for row in events:
        if "embedding_s" in row:
            layer_load = layer_branches = 0.0
        if "load_s" in row and "branches" in row:
            layer_load += row["load_s"]
            layer_branches += sum(row["branches"]["teacher"])
        if row.get("event") == "forward" and row["completed_layers"] == 40:
            forward_load.append(layer_load)
            forward_branches.append(layer_branches)
    projected_diagnostics = None
    if forward_load:
        length_factor = max(1.0, 274/max(t["input_tokens"] for t in prompts.values()))
        projected_diagnostics = sum(startup.values()) + p90(forward_load) + 150*p90(forward_branches)*length_factor
    return dict(open_pilot_complete=True,receipt_seconds=receipt["seconds"],startup_seconds=startup,
                p90_cap_seconds_by_domain=full_cap,
                full_cap_fits_180_per_domain=all(s is not None and s <= 180 for s in full_cap.values()),
                timeout_count=sum(r["stop"]=="timeout" for r in states.values()),
                projected_diagnostics_seconds=projected_diagnostics,
                subset_hard_task_budget_seconds=75*180 + sum(startup.values()))


def dd5_diagnostics_seconds(root):
    worst = asm = 0.0
    for arm in PRIMARY:
        rows = jsonl(root/f"{arm}.jsonl")
        assembly = next(row for row in rows if row["event"]=="assembly")
        asm = max(asm,assembly["duration"])
        events = [row for row in rows if row["event"]=="smoke_row"]
        bounds = [assembly["wall_utc"],*[row["wall_utc"] for row in events]]
        intervals = [b-a for a,b in zip(bounds,bounds[1:]) if b>a]
        worst = max(worst,p90(intervals))
    return 7*(asm+150*worst*1.25)


def schedule(args):
    as_of = datetime.fromisoformat(args.utc).astimezone(timezone.utc)
    prompts = {row["id"]:row for row in jsonl(args.open_prompts)}
    cal = {row["id"]:row for row in jsonl(args.cal_prompts)}
    pilot_eta = json.loads((args.run02/"eta.json").read_bytes())
    rates = {arm:dd5_rates(jsonl(args.run02/f"{arm}.jsonl"),prompts,
                          pilot_eta["arms"][arm]["receipt_seconds"]) for arm in PRIMARY}
    fallback = {domain:max(r["p90"][domain] for r in rates.values()) for domain in DOMAINS}
    startup_floor = max(r["startup_and_io_seconds"] for r in rates.values())
    for arm in ABLATIONS:
        try:
            receipt = read_receipt(args.run05_ablations,"run05-ablations",arm)
        except FileNotFoundError:
            receipt = None
        rows = [json.loads(p.read_bytes()) for p in (args.run05_ablations/"results/run05-ablations"/arm).glob("task-*.json")]
        if receipt is None or receipt["rc"] != 0 or len(rows) != len(cal):
            rates[arm] = dict(p90=fallback,startup_and_io_seconds=startup_floor,
                              open_calibration_complete=False)
            continue
        profile = dd5_rates(rows,cal,receipt["seconds"])
        rates[arm] = dict(p90={domain:max(profile["max"][domain],fallback[domain]) for domain in DOMAINS},
                          startup_and_io_seconds=max(profile["startup_and_io_seconds"],startup_floor),
                          open_calibration_complete=True)
    teacher = teacher_rates(args.run05_teacher,cal)
    ready = as_of
    counted = []
    for package,arms,n in (("primary",PRIMARY,100),("negative",("frozen2001",),100),
                           ("mechanism",("private2001","owner2001"),25)):
        per_arm = {arm:rates[arm]["startup_and_io_seconds"]+n*sum(rates[arm]["p90"].values()) for arm in arms}
        seconds = sum(per_arm.values())
        start = ready
        ready += timedelta(seconds=seconds*(1+RESERVE))
        counted.append(dict(package=package,arms=per_arm,tasks_per_domain=n,seconds=seconds,
                            seconds_with_reserve=seconds*(1+RESERVE),
                            start_utc=start.isoformat(),finish_utc=ready.isoformat()))
    optional = []
    for package,seconds in (
            ("diagnostics_dd5",dd5_diagnostics_seconds(args.run01)),
            ("diagnostics_teacher",teacher.get("projected_diagnostics_seconds")),
            ("teacher_subset",teacher.get("subset_hard_task_budget_seconds"))):
        optional.append(dict(package=package,projected_seconds=seconds,
                             projected_seconds_with_reserve=None if seconds is None else seconds*(1+RESERVE)))
    remaining = (DEADLINE-ready).total_seconds()
    return dict(forecast_utc=as_of.isoformat(),reserve_fraction=RESERVE,
                watchdog_cutoff_utc=DEADLINE.isoformat(),absolute_gpu_stop_utc=HARD_STOP.isoformat(),
                report_reserve_seconds=(HARD_STOP-DEADLINE).total_seconds(),
                method="p90 by arm/domain plus observed startup; max of six-item calibration and primary p90 for control estimates",
                ordered_admitted=counted,optional_for_conductor=optional,teacher_open_calibration=teacher,
                diagnostics_dd5_method="RUN-01 CUDA p90 forward intervals scaled 1.25 for changed lengths, plus one load per arm",
                available_seconds_after_admitted=remaining,
                risk_to_primary=datetime.fromisoformat(counted[0]["finish_utc"])>=DEADLINE
                or any(s*(1+RESERVE)>=14400 for s in counted[0]["arms"].values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--utc",required=True)
    for name in ("run01","run02","open-prompts","cal-prompts","run05-ablations","run05-teacher"):
        cli.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(schedule(cli.parse_args()),indent=2,sort_keys=True))
