"""Gross device energy over complete job intervals and the gaps between jobs."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from .energy import integrate


def costs(root, offset=3):
    zone = timezone(timedelta(hours=offset))
    samples = []
    with (root/'power.csv').open(encoding='utf8') as f:
        for r in csv.reader(f):
            if len(r) != 5 or r[3].strip() == 'N/A':
                continue
            ts = datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=zone)
            samples.append((ts.timestamp(),float(r[3])))
    with (root/'jobs.csv').open(encoding='utf8') as f:
        jobs = list(csv.DictReader(f))
    prev = float(jobs[0]['start_utc_s'])
    start = prev
    rows = []
    for job in jobs:
        a,b = float(job['start_utc_s']),float(job['end_utc_s'])
        if a < prev or b <= a:
            raise ValueError('overlapping or empty interval')
        args = json.loads(job['argv'])
        program = args[1] if args[0] == '-m' else args[0]
        measure = integrate(samples,a,b)
        rows.append(dict(job=job['job'],program=program,exit_code=int(job['exit_code']),
                         gap_before_s=a-prev,**measure))
        prev = b
    full = integrate(samples,start,prev)
    busy = sum(r['seconds'] for r in rows)
    job_j = sum(r['joules'] for r in rows)
    summary = dict(first_job=rows[0]['job'],last_job=rows[-1]['job'],start=start,end=prev,
                   offset=offset,full=full,jobs=len(rows),failed=sum(bool(r['exit_code']) for r in rows),
                   queue_seconds=busy,between_jobs_seconds=full['seconds']-busy,
                   queue_joules=job_j,between_jobs_joules=full['joules']-job_j)
    return rows,summary


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    data,total = costs(args.root)
    with (args.root/'job_costs.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    (args.root/'queue_costs.json').write_text(json.dumps(total,indent=2),encoding='utf8')
    print(total)
