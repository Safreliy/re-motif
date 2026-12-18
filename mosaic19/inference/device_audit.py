"""Join whole-device NVML samples to one inference attempt by time, never launcher PID."""
import csv
from decimal import Decimal
from pathlib import Path
import sys
from .network_audit import latest


def samples(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        t = int(Decimal(r['unix_s'])*10**9)
        total,free,used = (int(r[k]) for k in ('total_B','free_B','used_B'))
        assert 0<=free<=total and 0<=used<=total
        assert not out or t>out[-1][0]
        out.append((t,total,free,used,r['job']))
    assert out and len({r[1] for r in out})==1
    return out


def intervals(events):
    start = events[0]['utc_ns']
    yield 'all',start,events[-1]['utc_ns']
    left = start
    for event in events:
        name = event['event']
        if name not in ('loaded','total','sql','prompt','warmup','bench'):
            continue
        right = event['utc_ns']
        assert right>=left
        if name=='total':
            name = event['corpus']
        if name in ('warmup','bench'):
            name = f"{name}_{event['context']}_{event['rep']}"
        if name!='prompt':
            yield name,left,right
        left = right


def report(path,log=None):
    records = samples(path)
    events = latest(log) if log else []
    if log:
        assert len({r['pid'] for r in events})==1
        assert events[0]['event']=='start'
    windows = intervals(events) if events else [('monitor',records[0][0]-1,records[-1][0])]
    for label,lo,hi in windows:
        s = [r for r in records if lo<r[0]<=hi]
        if label=='all' and not s:
            raise ValueError('no time overlap')
        if label in ('monitor','all'):
            first = s[0][3]
            if label=='all':
                assert len({r[4] for r in s})==1
        ts = [lo]+[r[0] for r in s]+[hi]
        yield dict(monitor=path.name,pid=events[0]['pid'] if events else None,phase=label,
                   duration_s=(hi-lo)/1e9,samples=len(s),max_gap_s=max(b-a for a,b in zip(ts,ts[1:]))/1e9,
                   total=records[0][1],first_observed=first,jobs=' '.join(sorted({r[4] for r in s})),
                   min_free=min((r[2] for r in s),default=None),
                   max_used=max((r[3] for r in s),default=None))


if __name__=='__main__':
    rows = list(report(*map(Path,sys.argv[1:])))
    writer = csv.DictWriter(sys.stdout,rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
