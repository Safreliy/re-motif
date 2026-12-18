"""Compare controller and inference clocks, then sample individual warmed trials."""
import csv,json,sys
from pathlib import Path

def analyze(root,tag,number,monitor):
    events=list(map(json.loads,(root/f'infer_{tag}.jsonl').read_bytes().splitlines()))
    pid,={e['pid'] for e in events}
    task,=[j for j in map(json.loads,(root/'jobs.jsonl').read_bytes().splitlines()) if j['job']==number]
    assert task['code']==0 and tag in task['args']
    loaded,=[e for e in events if e['event']=='loaded']
    with (root/f'ops_nvml_{monitor}.csv').open() as h:
        samples=[(float(r['unix_s']),int(r['free_B'])) for r in csv.DictReader(h)
                 if r['job']==number and task['utc_start']<=float(r['unix_s'])<=task['utc_start']+task['seconds']]
    active=[s for s in samples if events[0]['utc_ns']/1e9<=s[0]<=events[-1]['utc_ns']/1e9]
    for e in events:
        if e['event']!='bench': continue
        end=e['utc_ns']/1e9
        begin=end-e['ttft']-len(e['generated'][1:])*e['decode_ms']/1000
        trial=[free for t,free in active if begin<=t<=end]
        yield dict(job=number,tag=tag,pid=pid,job_n=len(samples),events_n=len(active),
                   context=e['context'],rep=e['rep'],trial_n=len(trial),
                   min_nvml_free_B=min(trial,default=''),cuda_free_end_B=e['total']-e['physical_used_end'],
                   shared_delta_B=e['wddm']['shared']-loaded['wddm']['shared'])

if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=[r for args in [('q214','172','217_14216'),('chosenple1','273','273_8496')] for r in analyze(root,*args)]
    writer=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
