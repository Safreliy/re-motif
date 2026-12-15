"""Independent integration of board power samples on explicit job windows."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

from .paired import rows, digest


def series(path, offset):
    zone = timezone(timedelta(hours=offset))
    samples = []
    with path.open("rt", encoding="utf-8-sig") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)
            samples.append([stamp.timestamp(), *map(float, row[1:])])
    data = np.array(samples, dtype=float)
    if not np.isfinite(data).all() or not (np.diff(data[:, 0]) > 0).all():
        raise ValueError("invalid power records or time order")
    return data


def integrate(data, start, end):
    times = data[:, 0]
    if not times[0] <= start < end <= times[-1]:
        raise ValueError("time outside telemetry coverage")
    window = (times > start) & (times < end)
    sample_times = np.r_[start, times[window], end]
    widths = np.diff(sample_times)
    samples = np.interp(sample_times, times, data[:, 3])
    joules = np.dot(widths, (samples[1:] + samples[:-1]) / 2)
    return dict(seconds=end - start, intervals=len(widths), max_gap=float(max(widths)),
                watts=float(joules / (end - start)), joules=float(joules),
                peak_mib=float(data[window, 2].max()) if window.any() else None)


def summary(power, events, offset):
    records = list(rows(events))
    timeseries = series(power, offset)
    t = timeseries[:, 0]
    coverage = integrate(timeseries, t[0], t[-1])
    pending, finished, failed = {}, {}, []
    for event in records:
        if "job" not in event:
            continue
        job = event["job"]
        if "pid" in event:
            pending[job] = event["time"]
        if "result" in event:
            if event["result"] != 0:
                failed.append(job)
            if job in pending:
                start, end = pending.pop(job), event["time"]
                if t[0] <= start < end <= t[-1]:
                    finished[job] = integrate(timeseries, start, end)
    return dict(sha256={p.name: digest(p) for p in (power, events)}, samples=len(t),
                first=t[0], last=t[-1], coverage=coverage, offset=offset,
                median_gap=float(np.median(np.diff(t))), gaps_gt5=int((np.diff(t) > 5).sum()),
                median_utilization=float(np.median(timeseries[:, 1])),
                failed=failed, unfinished=list(pending), windows=finished)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("power", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("--offset", type=int, default=3, help="GPU machine local time offset from UTC")
    print(json.dumps(summary(**vars(parser.parse_args())), indent=2))
