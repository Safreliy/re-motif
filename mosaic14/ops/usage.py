"""Account completed serial jobs and observed GPU activity. No extrapolation."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, median

START = datetime.fromisoformat("2026-12-16T10:57:22.324252+00:00").timestamp()
STOP = datetime.fromisoformat("2026-12-16T14:50:00+00:00").timestamp()


def utc(epoch):
    return datetime.fromtimestamp(epoch,timezone.utc).isoformat(timespec="milliseconds")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def account(root):
    jobs, gaps, failures = [], [], []
    end = START
    current = None
    for at,event,*args in read(root/"events.jsonl"):
        if event=="start":
            if current:
                raise ValueError(("unfinished job",current))
            current = (at,args[0])
        if event!="end":
            continue
        begin,name = current
        current = None
        if args[0]!=name or at<begin or begin<end:
            raise ValueError("overlap or mismatched job")
        if args[1]:
            failures.append(dict(name=name,rc=args[1],elapsed=at-begin))
            continue
        if begin-end>=1:
            gaps.append(dict(start=utc(end),end=utc(begin),seconds=begin-end))
        end = at
        job = dict(name=name,start=utc(begin),end=utc(at),wall_s=at-begin)
        path = root/name/"metrics.jsonl"
        if path.exists():
            rows=read(path)
            if rows[-1]["event"]!="end":
                raise ValueError(name)
            probes=[p for r in rows for p in r.get("events",[])]
            job.update(train_s=rows[-1]["train_s"],tokens=rows[-1]["tokens"],
                       probe_s_in_train=sum(p.get("seconds",0) for p in probes),
                       eval_s_reported=sum(r.get("eval_s",0) for r in rows),
                       peak_alloc=max(r.get("peak_alloc",0) for r in rows))
        jobs.append(job)
    with (root/"gpu.csv").open() as f:
        samples=[list(map(float,row)) for row in csv.reader(f) if row]
    durations=[b[0]-a[0] for a,b in zip(samples,samples[1:])]
    if any(dt<=0 for dt in durations):
        raise ValueError("sample order")
    pairs=[(a,b,dt) for a,b,dt in zip(samples,samples[1:],durations) if dt<=5]
    gpu=dict(first=utc(samples[0][0]),last=utc(samples[-1][0]),count=len(samples),
             max_gap_s=max(durations,default=0),covered_s=sum(d for a,b,d in pairs),
             busy_estimate_s=sum((a[1]+b[1])*d/200 for a,b,d in pairs),
             energy_Wh=sum((a[3]+b[3])*d/7200 for a,b,d in pairs),
             median_util_pct=median(s[1] for s in samples),
             mean_util_pct=mean(s[1] for s in samples),
             peak_MiB=max(s[2] for s in samples),max_C=max(s[4] for s in samples))
    total=lambda key:sum(j.get(key,0) for j in jobs)
    return dict(first=utc(START),through=utc(end),deadline=utc(STOP),completed=len(jobs),
                successful_job_s=total("wall_s"),outside_successful_jobs_s=end-START-total("wall_s"),
                synchronized_train_s=total("train_s"),included_probe_s=total("probe_s_in_train"),
                peak_alloc=max((j.get("peak_alloc",0) for j in jobs),default=0),
                gpu=gpu,gaps_ge_1s=gaps,failures=failures,pending=current,jobs=jobs)


if __name__=="__main__":
    raw=Path(__file__).resolve().parents[1]/"raw"
    print(json.dumps(account(raw),indent=2))
