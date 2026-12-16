"""Account for synchronized training and wall time without double counting."""
import argparse
import csv
import statistics
import json
from datetime import datetime, timezone
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()] if path.exists() else []


def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds")


def coverage(spans):
    covered = 0
    end = None
    gaps = []
    for start, stop in sorted(spans):
        if stop < start:
            raise ValueError((start, stop))
        if end is not None and start - end >= 1:
            gaps.append(dict(start=utc(end), end=utc(start), seconds=start-end))
        covered += max(0, stop - max(start, end or start))
        end = max(end or stop, stop)
    return covered, gaps


def device_samples(path, spans):
    """Summarize entire-device readings, never extrapolate seconds or energy."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    if not records:
        return None
    times = [datetime.fromisoformat(r["utc"].replace("Z", "+00:00")).timestamp()
             for r in records]
    if any(t <= a for a, t in zip(times, times[1:])):
        raise ValueError("Device samples out of order")
    active = [r for t, r in zip(times, records) if any(a <= t <= b for a, b in spans)]
    util = [float(r["util_percent"]) for r in active]
    return dict(first=utc(times[0]), last=utc(times[-1]), count=len(records),
                max_gap_s=max((b-a for a, b in zip(times, times[1:])), default=None),
                samples_during_jobs=len(active),
                median_util_during_jobs_pct=statistics.median(util) if util else None,
                max_used_mib=max(int(r["used_MiB"]) for r in records),
                max_temperature_c=max(float(r["temperature_C"]) for r in records),
                max_power_w=max(float(r["power_W"]) for r in records))


def summarize(raw):
    queue = read(raw / "queue.jsonl")
    measurements = read(raw / "runs" / "measurement.jsonl")
    runs = []
    partial = []
    queued = {row["name"] for row in queue}
    for path in sorted((raw / "runs").glob("*/metrics.jsonl")):
        rows = read(path)
        name = path.parent.name
        if not rows or rows[-1]["event"] != "end":
            partial.append(name)
            continue
        final = rows[-1]
        train = [r for r in rows if r["event"] == "train"]
        if sum(r["n_tokens"] for r in train) != final["tokens"]:
            raise ValueError(f"Token count mismatch: {name}")
        runs.append(dict(name=name, start=rows[0]["utc_epoch"], end=final["utc_epoch"],
                         tokens=final["tokens"], train_s=final["train_s"],
                         tokens_s=final["tokens"]/final["train_s"],
                         peak=max(r["peak_alloc"] for r in train),
                         peak_reserved=max(r["peak_reserved"] for r in train)))
    # The profile and tune runs predate queue.jsonl.
    jobs = queue + measurements + [r for r in runs if r["name"] not in queued]
    interrupted = read(raw / "interrupt_narrow43.jsonl")
    discarded = 0
    if interrupted:
        saved = max(r["train_s"] for r in interrupted if r["event"] == "dev")
        discarded = interrupted[-1]["train_s"] - saved
        jobs.append(dict(name="narrow_43_interrupted", ok=False,
                         start=interrupted[0]["utc_epoch"], end=interrupted[-1]["utc_epoch"],
                         peak=max(r.get("peak_alloc", 0) for r in interrupted)))
    retrieval = read(raw / "retrieval_queue.jsonl")
    retrieval_s, retrieval_tokens = 0., 0
    for row in retrieval:
        jobs.append(row)
        if not row["ok"]:
            continue
        history = read(raw / "retrieval" / (row["name"]+".jsonl"))
        if history[-1]["event"] != "test":
            raise ValueError(f"Incomplete retrieval run {row['name']}")
        last = next(r for r in reversed(history) if r["event"] == "dev")
        retrieval_tokens += last["tokens"]
        retrieval_s += last["train_s"]
    timed = read(raw / "timed_queue.jsonl")
    timed_s, timed_tokens = 0., 0
    for row in timed:
        jobs.append(row)
        if not row["ok"]:
            continue
        (dev,) = read(raw / "timed" / (row["name"]+".jsonl"))
        if not dev["before_last_s"] < dev["budget_s"] <= dev["train_s"]:
            raise ValueError(f"Budget not bracketed for {row['name']}")
        timed_s += dev["train_s"]
        timed_tokens += dev["tokens"]
    spans = [(j["start"], j["end"]) for j in jobs]
    covered, gaps = coverage(spans)
    bench_s = sum(row["prefill_s"]*row["repeat"] + row["decode_s"]
                  for p in (raw/"runs").glob("bench_*.jsonl") for row in read(p))
    batch_s = sum(row["prefill_s"]*row["repeat"] + row["decode_s"]
                  for p in (raw/"batched").glob("b*.jsonl") for row in read(p))
    tokens = sum(r["tokens"] for r in runs)
    seconds = sum(r["train_s"] for r in runs)
    start = min(a for a, b in spans)
    end = max(b for a, b in spans)
    return dict(first=utc(start), last=utc(end), span_s=end-start, covered_wall_s=covered,
                device_samples=device_samples(raw/"telemetry.csv", spans),
                gaps_s=end-start-covered, gaps_ge_1s=gaps, lm_completed=len(runs),
                discarded_s=discarded, lm_partial=partial, lm_tokens=tokens, lm_train_s=seconds,
                lm_tokens_s=tokens/seconds, measured_inference_s=bench_s,
                measured_batched_s=batch_s,
                lm_peak_alloc=max(r["peak"] for r in runs),
                lm_peak_reserved=max(r["peak_reserved"] for r in runs),
                peak_alloc_any=max(r["peak"] for r in jobs),
                attempts=len(jobs), errors=sum(not j.get("ok", True) for j in jobs),
                timed_completed=sum(r["ok"] for r in timed), timed_train_s=timed_s,
                timed_tokens=timed_tokens, all_training_s=seconds+timed_s+retrieval_s,
                retrieval_completed=sum(r["ok"] for r in retrieval),
                retrieval_train_s=retrieval_s, retrieval_tokens=retrieval_tokens,
                measurement_tasks=len(measurements), runs=sorted(runs, key=lambda r: r["start"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw), indent=2))
