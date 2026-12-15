"""Cross-check single-board D8E counters with the operator's nvidia-smi series."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from statistics import mean


def integrated_watts(telemetry, t0, t1):
    """Piecewise linear board power, clipped at the exact steady-state interval."""
    if not telemetry[0][0] <= t0 < t1 <= telemetry[-1][0]:
        raise ValueError("Telemetry must bracket the steady-state interval")
    joules = 0.
    for a, b in zip(telemetry, telemetry[1:]):
        left, right = max(a[0], t0), min(b[0], t1)
        if right > left:
            slope = (b[3]-a[3])/(b[0]-a[0])
            joules += (right-left)*(a[3]+slope*((left-a[0])+(right-a[0]))/2)
    return joules/(t1-t0)


def windows(root, power_file, offset_hours=3):
    local = timezone(timedelta(hours=offset_hours))
    telemetry = []
    with power_file.open(encoding="utf8") as handle:
        for stamp, load, mib, watts, celsius in csv.reader(handle):
            t = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=local).timestamp()
            telemetry.append((t, int(load), int(mib), float(watts), int(celsius)))
    result = []
    for path in root.glob("*.json"):
        info = json.loads(path.read_text(encoding="utf8"))
        if "large" not in info:
            continue
        x = info["large"]
        t0, t1 = x["start_unix"], x["end_unix"]
        samples = [r for r in telemetry if t0 <= r[0] <= t1]
        if len(samples) < 10 or x["throughput_s"] < 60:
            raise ValueError(f"Insufficient data in {path}")
        queries = x["batch"]*x["throughput_steps"]
        mj = x["board_end_mJ"]-x["board_start_mJ"]
        if abs(mj/queries-x["board_J_1k"]) > 1e-7:
            raise ValueError("Inconsistent energy counter")
        result.append(dict(variant=info["variant"], repeat=info["round"], start_unix=t0, end_unix=t1,
                           seconds=x["throughput_s"], queries=queries, samples=len(samples),
                           counter_J_1k=mj/queries, counter_W=mj/1000/x["throughput_s"],
                           integrated_W=integrated_watts(telemetry, t0, t1),
                           sampled_W=mean(s[3] for s in samples), sampled_gpu_pct=mean(s[1] for s in samples),
                           peak_sampled_MiB=max(s[2] for s in samples), peak_C=max(s[4] for s in samples)))
    return sorted(result, key=lambda row: row["start_unix"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--power", type=Path)
    p.add_argument("--offset", type=int, default=3, help="server time zone offset in hours")
    args = p.parse_args()
    rows = windows(args.root, args.power or args.root/"power.csv", args.offset)
    (args.root/"energy.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf8")
