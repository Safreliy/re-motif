"""Pair NVML samples with completed jobs and WDDM process snapshots."""
from pathlib import Path
import argparse,csv,json,sys
from datetime import datetime,timezone

def utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='milliseconds')

def summarize(root,numbers):
    jobs={j['job']:j for j in map(json.loads,(root/'jobs.jsonl').read_bytes().splitlines())}
    for number in numbers:
        job=jobs[number]
        opts=job['args']
        tag=opts[opts.index('--tag')+1]
        events=list(map(json.loads,(root/f'infer_{tag}.jsonl').read_bytes().splitlines()))
        start=job['utc_start']
        end=start+job['seconds']
        events=[e for e in events if start<=e['utc_ns']/1e9<=end]
        pid,={e['pid'] for e in events}
        logs=[]
        for f in root.glob('ops_nvml_*.csv'):
            with f.open() as h:
                samples=[(float(r['unix_s']),int(r['total_B']),int(r['free_B']),int(r['used_B'])) for r in csv.DictReader(h)
                         if r['job'] in (number,'pre'+number)]
            times=[s for s in samples if start<=s[0]<=end]
            before=[s for s in samples if s[0]<start]
            if times:
                logs.append((bool(before),len(times),f.name,times,before))
        _,_,name,times,before=max(logs)
        assert all(t==f+u for _,t,f,u in times)
        peak=max(times,key=lambda x:x[3])
        proc=[e['wddm'] for e in events if e.get('wddm') and e['wddm'].get('dedicated')]
        yield dict(job=number,tag=tag,pid=pid,code=job['code'],source=name,start=utc(start),end=utc(end),
                   before_utc=utc(before[-1][0]) if before else '',before_used_B=before[-1][3] if before else '',
                   first_after_ms=round((times[0][0]-start)*1000),n=len(times),max_gap_ms=round(1000*max(b[0]-a[0] for a,b in zip(times,times[1:]))),
                   peak_utc=utc(peak[0]),total_B=peak[1],min_free_B=peak[2],max_used_B=peak[3],
                   max_dedicated_B=max(e['dedicated'] for e in proc),max_shared_B=max(e['shared'] for e in proc),
                   max_allocated_B=max(e['peak_allocated'] for e in events),max_reserved_B=max(e['peak_reserved'] for e in events))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('numbers',nargs='+')
    p.add_argument('--root',type=Path,default=Path('scratch/mirror'))
    args=p.parse_args()
    rows=list(summarize(args.root,args.numbers))
    out=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
