"""Integrate RTX telemetry once per monitored interval, without inferring missing loads."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic3/operator'
MAX_DT=6.0


def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='milliseconds')


def read_sessions(name,base):
    extra=base/'smi-recovery.json'
    backup=json.loads(extra.read_bytes()) if extra.exists() else []
    for f in sorted(base.glob('*.monitor.json')):
        raw=json.loads(f.read_bytes())
        start,end=raw['start'],raw['end']
        # Merge observations before forming any pairs. Duplicate timestamps get one weight.
        samples={x[0]:x[1:] for x in backup if start<=x[0]<=end}
        for row in raw['samples']:
            assert start<=row[0]<=end
            samples[row[0]]=row[1:]
        yield name,start,end,sorted(samples.items())


def integrate(sessions):
    elapsed=observed=0.
    totals=[0.]*4
    missing=[]
    n=0
    windows=0
    for name,start,end,rows in sessions:
        assert start<end
        elapsed+=end-start
        n+=len(rows)
        if not rows:
            missing.append((name,start,end))
            continue
        missing.append((name,start,rows[0][0]))
        missing.append((name,rows[-1][0],end))
        for (a,x),(b,y) in zip(rows,rows[1:]):
            dt=b-a
            assert dt>0 and len(x)==len(y)==4 and 0<=x[0]<=100 and 0<=y[0]<=100
            if dt>MAX_DT:
                missing.append((name,a,b))
                continue
            windows+=1
            observed+=dt
            for i in range(4):
                totals[i]+=dt*(x[i]+y[i])/2
    unavailable=sum(b-a for _,a,b in missing)
    assert abs(observed+unavailable-elapsed)<1e-5
    u=totals[0]
    means=[t/observed if observed else None for t in totals]
    return dict(queues=len({name for name,*_ in sessions}),sessions=len(sessions),
                samples=n,intervals=windows,elapsed_s=elapsed,observed_s=observed,
                missing_s=unavailable,coverage=observed/elapsed,
                observed_util_percent=means[0],observed_memory_mib=means[1],
                observed_power_w=means[2],observed_temperature_c=means[3],
                missing_zero_util_percent=u/elapsed,
                missing_full_util_percent=(u+100*unavailable)/elapsed,
                long_gaps=[dict(queue=name,from_utc=utc(a),to_utc=utc(b),seconds=b-a)
                           for name,a,b in missing if b-a>MAX_DT])


def calculate():
    ledger=json.loads((ROOT/'ledger.json').read_bytes())
    runs=ledger['queues']
    sessions=sorted((s for name in runs for s in read_sessions(name,ROOT/name)),key=lambda x:x[1])
    assert len(sessions)==28 and len(runs)==27
    assert all(a[2]<=b[1] for a,b in zip(sessions,sessions[1:]))
    groups={k:section['names'] for k,section in ledger['sections'].items()}
    assert sorted(sum(groups.values(),[]))==sorted(runs)
    assert len(groups['frozen'])==12
    per_queue={name:integrate([s for s in sessions if s[0]==name]) for name in runs}
    for name,details in runs.items():
        assert abs(per_queue[name]['elapsed_s']-details['elapsed_s'])<1e-5
        assert per_queue[name]['samples']==details['samples']
    controls=json.loads((ROOT/'controls'/'coverage.json').read_bytes())
    for k in ('coverage','observed_s','observed_util_percent'):
        assert abs(per_queue['controls'][k]-controls[k])<1e-7
    return dict(max_interval_s=MAX_DT,all=integrate(sessions),
                sections={k:integrate([s for s in sessions if s[0] in names])
                          for k,names in groups.items()},queues=per_queue)


if __name__=='__main__':
    print(json.dumps(calculate(),indent=1))
