"""Reconcile process-level records, lock digests and physical device telemetry."""
import ast, json, sys, statistics
from pathlib import Path
from hashlib import sha256
from collections import Counter

def read(path):
    return json.loads(path.read_bytes())

def classify(name):
    if name=="replica":return "technical_repeat"
    if name.startswith(('ms','es','ws')):return 'source'
    if name in ('p01','p04'):return 'failed'
    if name.startswith('p0') and name not in ('p07','p08'):return 'profile'
    if name.startswith('h'):return 'confirm'
    if name.startswith(('t20s','p07','p08','trace')):return 'diagnostic'
    if name.startswith(('m20s','m100s','x20s','c20s','c100s','u20s','u100s','w20s')):return 'official'
    return 'dev'

def reconcile(root,partial=False):
    lock=read(root/'lock.json')['plans']
    procs=[ast.literal_eval(s) for s in (root/'runner.log').read_text().splitlines()
           if s.startswith("{'plan':")]
    monitor=read(root/'monitor_26832.json')
    recovery=root/'interruption'
    failed_retry=None
    if (recovery/'check.json').exists():
        before=read(recovery/'monitor_26832.json')
        after=read(recovery/'monitor_2680.json')
        assert before+after==monitor
        check=read(recovery/'check.json')
        prior=read(recovery/'m100s16.pid.json')
        assert check['prior']==prior and check['counts']['parents']==72
        failed_retry=read(recovery/'retry/m100s16.failed')
        assert failed_retry==check['retry'] and read(root/'m100s16.done')==check['complete']
        assert procs.count(failed_retry)==1 and procs.count(check['complete'])==1
        # Last known active sample, not an inferred time of failure.
        stopped=dict(prior,end=before[-1][0],code=-1,lower_bound=True)
        procs.insert(procs.index(failed_retry),stopped)
    markers={p.stem:p for ext in ('done','failed') for p in root.glob('*.'+ext)}
    total=Counter()
    missing=[]
    for idx,r in enumerate(procs):
        name=Path(r['plan']).stem
        assert idx==0 or r['start']>=procs[idx-1]['end']
        assert r['end']>=r['start']
        if r.get('lower_bound') or r==failed_retry:
            assert r['code']!=0 and r['plan']=='m100s16.plan'
        elif name not in markers:
            missing.append(name)
        else:
            assert read(markers[name])==r,(name,'marker')
        if r['plan'] in lock:
            assert lock[r['plan']]==r['sha256']
        else:
            assert sha256((root/r['plan']).read_bytes()).hexdigest()==r['sha256'],name
        total[classify(name) if not r['code'] else 'failed']+=r['end']-r['start']
    if not partial:
        assert not missing and len(markers)+(2 if failed_retry else 0)==len(procs)
    times=[row[0] for row in monitor]
    intervals=[b-a for a,b in zip(times,times[1:])]
    assert min(intervals)>0
    def active(t):
        return any(r['start']<=t<=r['end'] for r in procs)
    util=[r[1] for r in monitor]
    occupied=[r[1] for r in monitor if active(r[0])]
    status=dict(processes=len(procs),seconds=total,samples=len(monitor),first=times[0],last=times[-1],
                active_samples=len(occupied),gpu_mean=statistics.mean(util),
                gpu_active=statistics.mean(occupied),peak_mib=max(v[2] for v in monitor),
                max_temp=max(v[4] for v in monitor),interval=statistics.median(intervals),
                max_interval=max(intervals),missing=missing,
                process_duty=sum(total.values())/(procs[-1]['end']-procs[0]['start']),
                monitor_duty=sum(max(0,min(times[-1],r["end"])-max(times[0],r["start"])) for r in procs)/(times[-1]-times[0]),
                first_plan=procs[0]['start'],last_plan=procs[-1]['end'],
                average_w=statistics.mean(v[3] for v in monitor),
                unobserved_s=sum(i for i in intervals if i>5),
                device_kwh=sum((a[3]+b[3])*(b[0]-a[0])/2 for a,b in zip(monitor,monitor[1:]) if b[0]-a[0]<=5)/3600000)
    if not partial:
        (root/'ledger.json').write_text(json.dumps(procs,indent=1))
        (root/'usage.json').write_text(json.dumps(status,indent=1))
    return status

if __name__=='__main__':
    print(json.dumps(reconcile(Path(sys.argv[1]),'--partial' in sys.argv),indent=1))
