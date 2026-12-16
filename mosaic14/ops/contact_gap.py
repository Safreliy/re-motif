"""Determine whether the loss of SSH contact interrupted the GPU worker."""
from datetime import datetime,timezone
from pathlib import Path
import csv
import json
from usage import read,utc
from telemetry import measured

RAW=Path(__file__).resolve().parents[1]/'raw'
LAST=1797424922.7951028


def report():
    event=RAW/'reconnected.json'
    base=dict(last_synchronized_sample=utc(LAST),
              observed_error='Connection closed by relay before remote command',
              previous_worker=29232,previous_watchdog=2372)
    if not event.exists():
        return dict(**base,verification='pending')
    evidence=json.loads(event.read_text())
    end=datetime.fromisoformat(evidence['utc']).timestamp()
    with (RAW/'gpu.csv').open() as f:
        samples=[list(map(float,row)) for row in csv.reader(f) if row]
    if samples[-1][0]<end:
        return dict(**base,verification='awaiting synchronization')
    markers=[row for row in read(RAW/'events.jsonl') if LAST<=row[0]<=end]
    points=[row[0] for row in samples if LAST<=row[0]<=end]
    gaps=[dict(start=utc(a[0]),seconds=b[0]-a[0])
          for a,b in zip(markers,markers[1:])
          if a[1]=='end' and b[1]=='start' and b[0]-a[0]>=1]
    return dict(**base,verification='synchronized',recovered_utc=utc(end),
                since_last_sample_s=end-LAST,
                same_worker=evidence['workers']==[base['previous_worker']],
                same_watchdog=evidence['watchers']==[base['previous_watchdog']],
                completed=[r[2] for r in markers if r[1]=='end' and r[3]==0],
                failures=[r for r in markers if r[1]=='end' and r[3]!=0],
                restarts=sum(r[1]=='boot' for r in markers),
                process_gaps_ge_1s=gaps,
                max_device_gap_s=max(b-a for a,b in zip([LAST]+points,points+[end])),
                gpu=measured([(LAST,end)],samples))


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
