"""Read-only status from atomic outputs. Run in the Windows dispatcher directory."""
import collections,json,statistics,sys,time,datetime
from pathlib import Path

def load(path):
    return json.loads(Path(path).read_bytes())

def stamp(t):
    return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat(timespec='seconds')

def shape(job):
    if job['method']=='source':
        return ('source',job['steps'],bool(job.get('resume')))
    # The ridge, IV and CNN jobs all omit steps. Separate their measured
    # service times instead of charging every remaining CNN the median IV cost.
    if job['method'] in ('cnn','cnn_aug','linear_q4','iv_static','iv_grow'):
        return ('baseline',job['method'],job['task']=='c10all')
    return ('fit',job.get('steps',0),bool(job.get('aug')),bool(job.get('fixed')),job.get('control'),job.get('spatial'))

def status():
    now=time.time()
    runner=load('runner.json')
    samples=load('monitor_%d.json'%runner['pid'])
    recent=[r for r in samples if r[0]>=now-300]
    out=dict(now=stamp(now),pid=runner['pid'],deadline=stamp(runner['deadline']),
             age=round(now-samples[-1][0],1),samples=len(samples),
             gpu=round(statistics.mean(r[1] for r in samples),2),
             failed=[p.stem for p in Path('.').glob('*.failed')],queue=[])
    if recent:
        out.update(last5m=round(statistics.mean(r[1] for r in recent),2),
                   peakMiB=max(r[2] for r in recent))
    for file in sorted(Path('.').glob('*.plan')):
        if file.with_suffix('.done').exists() or file.with_suffix('.failed').exists():
            continue
        jobs=load(file)['jobs']
        pid=file.with_suffix('.pid.json')
        progress=dict(name=file.stem,total=len(jobs))
        if pid.exists():
            proc=load(pid)
            root=Path(file.stem)
            timings=collections.defaultdict(list)
            missing=[]
            for j in jobs:
                record=root/(j['id']+'.json')
                if record.is_file():
                    r=load(record)
                    timings[shape(j)].append(r.get('seconds',r.get('total_s',0)))
                else:
                    missing.append(j)
            progress.update(pid=proc['pid'],start=stamp(proc['start']),completed=len(jobs)-len(missing))
            if missing and timings:
                fallback=statistics.mean(t for tt in timings.values() for t in tt)
                eta=sum(statistics.median(timings[shape(j)]) if shape(j) in timings else fallback for j in missing)
                progress.update(next=missing[0]['id'],eta=stamp(now+eta),seconds_left=round(eta))
        out['queue'].append(progress)
    return out

if __name__=='__main__':
    print(json.dumps(status()))
