"""Independent verification of the published archive inventory and final GPU log."""
import csv
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from .timeline import replay_timeline, series, integrate, rows, digest, stamp
from .reproduce import extract, equal
from .bank import read


def verify(results, queue):
    items = (results/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    checked = set()
    for line in items:
        expected,name = line.split('  ',1)
        if name in checked or '..' in Path(name).parts or Path(name).is_absolute() or digest(results/name)!=expected:
            raise ValueError(name)
        checked.add(name)
    if len(checked)!=146:
        raise ValueError('inventory size')
    extract(results/'queue.tar.gz',queue)
    for file in ('jobs.csv','job_costs.csv','queue_costs.json'):
        if digest(results/file)!=digest(queue/file):
            raise ValueError(file)
    data = replay_timeline(queue)
    equal(read(Path(__file__).parent/'results/timeline.json'),data,'timeline')
    ref = read(results/'queue_costs.json')
    equal(ref['full'],{k:data['overall'][k] for k in ref['full']},'power')
    power = series(queue/'power.csv',3)
    def parsed(name):
        with (queue/name).open(encoding='utf-8-sig') as stream:
            return list(csv.DictReader(stream))
    jobs = parsed('jobs.csv')
    failed = []
    totals = {'seconds':0.,'joules':0.}
    for job,cost in zip(jobs,parsed('job_costs.csv'),strict=True):
        if job['job']!=cost['job'] or job['exit_code']!=cost['exit_code']:
            raise ValueError(job['job'])
        value=integrate(power,float(job['start_utc_s']),float(job['end_utc_s']))
        # The operator records full sampling gaps straddling each boundary.
        t = power[:,0]
        selected = (t[:-1]<float(job['end_utc_s'])) & (t[1:]>float(job['start_utc_s']))
        value['max_gap'] = float(np.diff(t)[selected].max())
        for k in ('joules','seconds','watts','max_gap','intervals'):
            equal(float(cost[k]),value[k],k)
        for k in totals:
            totals[k]+=value[k]
        if int(job['exit_code']):
            failed.append(dict(job=job['job'],seconds=value['seconds'],joules=value['joules']))
    events=list(rows(queue/'events.jsonl'))
    if (not events[-1].get('stopped') or events[-1]['time']<=ref['end']
        or {e['job'] for e in events if 'job' in e}!={x['job'] for x in jobs}
        or len(jobs)!=ref['jobs'] or len(failed)!=ref['failed'] or data['unregistered']):
        raise ValueError('incomplete queue')
    for k in totals:
        equal(ref['queue_'+k],totals[k],k)
        equal(ref['between_jobs_'+k],data['gaps'][k],k)
    return dict(files=len(checked),inventory_sha256=digest(results/'SHA256SUMS'),jobs=len(jobs),
                stopped_unix=events[-1]['time'],stopped_utc=stamp(events[-1]['time']),
                pid=int((queue/'worker.pid').read_text().strip()),processes=totals,failed=failed,
                failure_totals={k:sum(row[k] for row in failed) for k in totals})


if __name__ == '__main__':
    with TemporaryDirectory() as dest:
        print(json.dumps(verify(Path('mosaic8/results'),Path(dest)),indent=2))
