"""Validate the serial job register and split sampled GPU energy by process interval."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

from .paired import rows, digest
from .telemetry import series, integrate


def stamp(value):
    return datetime.fromtimestamp(value,timezone.utc).isoformat(timespec='seconds')


def replay_timeline(path, offset=3):
    power, events, register = [path / key for key in ('power.csv','events.jsonl','jobs.csv')]
    samples = series(power, offset)
    with register.open(encoding='utf-8-sig') as stream:
        jobs = list(csv.DictReader(stream))
    starts, exits = {}, {}
    for event in rows(events):
        if 'pid' in event and 'job' in event:
            starts[event['job']] = event
        elif 'result' in event and 'job' in event:
            exits[event['job']] = event
    if len({j['job'] for j in jobs}) != len(jobs):
        raise ValueError('duplicate job in register')
    totals = defaultdict(lambda: dict(runs=0, seconds=0., joules=0.))
    previous = None
    errors = []
    for job in jobs:
        i = job['job']
        start, end = float(job['start_utc_s']), float(job['end_utc_s'])
        code, args = int(job['exit_code']), json.loads(job['argv'])
        if (starts[i]['time'] != start or starts[i]['pid'] != int(job['pid']) or starts[i]['args'] != args
                or exits[i]['time'] != end or exits[i]['result'] != code):
            raise ValueError('job register differs from events ' + i)
        if code:
            errors.append(i)
        if previous is None:
            first = start
        elif previous > start:
            raise ValueError('concurrent jobs')
        previous = end
        cmd = args[1] if args[0] == '-m' else args[0]
        channel = cmd.split('.')[1] if cmd.startswith('mosaic8.') else 'other'
        values = integrate(samples, start, end)
        totals[channel]['runs'] += 1
        for name in ('seconds','joules'):
            totals[channel][name] += values[name]
    last = previous
    overall = integrate(samples, first, last)
    gaps = {field:overall[field]-sum(row[field] for row in totals.values()) for field in ('seconds','joules')}
    selected = samples[(samples[:,0] >= first) & (samples[:,0] <= last)]
    timeline = []
    # Rolling bins keep the source HTML small for the complete four-hour session.
    for group in np.array_split(selected, min(144,len(selected))):
        timeline.append([round(float(group[:,1].mean()),1),round(float(group[:,2].max()),1),
                         round(float(group[:,3].mean()),1)])
    return dict(start=stamp(first), end=stamp(last), overall=overall, by_module=dict(totals), gaps=gaps,
                failed=errors, first_job=jobs[0]['job'], last_job=jobs[-1]['job'],
                unregistered=sorted(set(exits)-{j['job'] for j in jobs}), samples=len(selected),
                period=float(np.median(np.diff(selected[:,0]))),
                timeline=timeline, sha256={f.name:digest(f) for f in (power,events,register)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(replay_timeline(args.directory), indent=2))
