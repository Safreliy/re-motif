"""Chronological whole-device utilization with a separate queue occupancy metric."""
from datetime import datetime, timezone
from statistics import median
from math import isfinite

from experiments.mosaic5.telemetry_ledger import summarize


def utc(epoch):
    return datetime.fromtimestamp(epoch,timezone.utc).isoformat(timespec='seconds')


def usage(points, ledger, minutes=10):
    if len(points)<2 or not ledger:
        raise ValueError('telemetry unavailable')
    for p in points:
        if len(p)!=5 or not all(map(isfinite,p)) or not 0<=p[1]<=100:
            raise ValueError('invalid monitor reading')
    gaps=[b[0]-a[0] for a,b in zip(points,points[1:])]
    if min(gaps)<=0:
        raise ValueError('monitor clock not monotonic')
    missing=[(a[0],b[0]) for a,b in zip(points,points[1:]) if b[0]-a[0]>5]
    sorted_rows=sorted(ledger,key=lambda r:r['start'])
    for i,row in enumerate(sorted_rows):
        if not isfinite(row['start']) or not isfinite(row['end']) or row['end']<row['start']:
            raise ValueError('invalid plan timestamps')
        if i and row['start']<sorted_rows[i-1]['end']:
            raise ValueError('overlapping operator plans')
    first,last=points[0][0],points[-1][0]
    active=[any(j['start']<=x[0]<=j['end'] for j in sorted_rows) for x in points]
    def busy(a,b):
        return sum(max(0,min(b,row['end'])-max(a,row['start'])) for row in sorted_rows)
    def attempt(row):
        return dict(plan=row['plan'],code=row['code'],start=utc(row['start']),
                    end=utc(row['end']),seconds=row['end']-row['start'])
    interrupted={r['plan'] for r in sorted_rows if r['code']==-1}
    chunks=[]
    if minutes<=0:
        raise ValueError("bin duration")
    cursor=first
    while cursor<=last:
        limit=cursor+60*minutes
        selected=[p for p in points if cursor<=p[0]<limit]
        if selected:
            chunks.append(dict(utc=utc(cursor),until=utc(min(limit,last)),
                               gap_s=sum(max(0,min(limit,b)-max(cursor,a)) for a,b in missing),
                               queue_s=busy(max(cursor,first),min(limit,last)),**summarize(selected)))
        cursor=limit
    during=summarize([p for p,a in zip(points,active) if a])
    outside=summarize([p for p,a in zip(points,active) if not a])
    return dict(first=utc(first),last=utc(last),span_s=last-first,
                plans=len(ledger),failures=[attempt(r) for r in sorted_rows if r['code']!=0],
                interrupted=[attempt(r) for r in sorted_rows if r['plan'] in interrupted],
                gaps=[dict(start=utc(a),end=utc(b),seconds=b-a) for a,b in missing],
                observed_s=sum(g for g in gaps if g<=5),
                first_plan=utc(sorted_rows[0]['start']),last_plan=utc(sorted_rows[-1]['end']),
                median_interval_s=median(gaps),max_interval_s=max(gaps),
                over_5s=sum(g>5 for g in gaps),worker_wall_s=busy(first,last),
                total_plan_s=sum(j['end']-j['start'] for j in ledger),
                worker_wall_fraction=busy(first,last)/(last-first),
                all=summarize(points),during_plans=during,outside_plans=outside,chunks=chunks)



def check_attempts(points,ledger,plans):
    """Interrupted runs keep the frozen plan and restart from a fresh process."""
    for r in ledger:
        if r['plan'] in plans and r['sha256']!=plans[r['plan']]:
            raise ValueError('plan SHA mismatch '+r['plan'])
    for r in ledger:
        if r['code']!=-1:
            continue
        matches=[row for row in ledger if row['plan']==r['plan']]
        if [m['code'] for m in matches]!=[-1,1,0] or r['plan'] not in plans:
            raise ValueError('attempt order '+r['plan'])
        if not any(a[0]==r['end'] and b[0]-a[0]>5 for a,b in zip(points,points[1:])):
            raise ValueError('interruption boundary')


def reconcile(points, ledger, measurements, plans=None):
    """Check operator totals without relying on the runner's stage classification."""
    from .analysis import close
    result=usage(points,ledger)
    if plans is not None:
        check_attempts(points,ledger,plans)
    expected=dict(processes=len(ledger),samples=len(points),first=points[0][0],last=points[-1][0],
        gpu_mean=result['all']['mean_gpu_pct'],gpu_active=result['during_plans']['mean_gpu_pct'],
        peak_mib=result['all']['peak_used_mib'],active_samples=result['during_plans']['samples'],
        max_temp=result['all']['peak_c'],average_w=result['all']['mean_w'],
        interval=result['median_interval_s'],max_interval=result['max_interval_s'],
        monitor_duty=result['worker_wall_fraction'],
        device_kwh=sum((b[0]-a[0])*(a[3]+b[3]) for a,b in zip(points,points[1:])
                       if b[0]-a[0]<=5)/7200000)
    for k,v in expected.items():
        close(measurements[k],v,'GPU '+k)
    close(sum(measurements['seconds'].values()),result['total_plan_s'],'GPU worker duration')
    result['device_kwh']=expected['device_kwh']
    result['seconds']=measurements['seconds']
    return result
