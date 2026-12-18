"""Placement and independent indicators of physical memory pressure by context."""
import csv
from pathlib import Path
import sys
from .network_audit import latest,logs
from .device_audit import samples


def summarize(roots):
    monitors = {p.name:p for root in roots for p in root.glob('ops_nvml_*.csv')}
    streams = {k:samples(v) for k,v in monitors.items()}
    for path in logs(roots):
        events = latest(path)
        if not events or events[0]['args']['depth']!=40:
            continue
        args = events[0]['args']
        if not any(r['event']=='bench' for r in events):
            continue
        assert len({r['pid'] for r in events})==1
        loaded, = [r for r in events if r['event']=='loaded']
        base = loaded['wddm']['shared']
        for ctx in args['contexts']:
            measured = [r for r in events if r['event']=='bench' and r['context']==ctx]
            if len(measured)!=args['repeats']:
                continue
            warm, = [r for r in events if r['event']=='warmup' and r['context']==ctx]
            assert [r['rep'] for r in measured]==list(range(args['repeats']))
            start,end = warm['utc_ns'],measured[-1]['utc_ns']
            assert start<end
            # Prefer complete coverage, then the monitor named after the job.
            candidates = []
            for name,series in streams.items():
                window = [r for r in series if start<r[0]<=end and r[4].isdigit()]
                if not window:
                    continue
                job, = {r[4] for r in window}
                times = [start]+[r[0] for r in window]+[end]
                gap = max(b-a for a,b in zip(times,times[1:]))/1e9
                candidates.append((gap>1,not name.startswith(f'ops_nvml_{job}_'),gap,name,job,window))
            gap = name = job = None
            window = []
            if candidates:
                _,_,gap,name,job,window = min(candidates)
            yield dict(tag=args['tag'],pid=loaded['pid'],dense=args['dense'],ple=args['ple'],
                       ordered=args.get('ordered_bank',False),compact_ple=args.get('compact_ple',False),hot=args['hot'],context=ctx,n=len(measured),
                       weights_cuda=loaded['registered_cuda'],
                       weights_cpu=loaded['registered_cpu']+loaded['ple_cpu_bytes'],
                       cache_cuda=max(r['cache_storage']['cuda:0'] for r in measured),
                       cache_cpu=max(r['cache_storage'].get('cpu',0) for r in measured),
                       cuda_min_free_end=min(r['total']-r['physical_used_end'] for r in measured),
                       shared_loaded=base,shared_delta=max(r['wddm']['shared'] for r in measured)-base,
                       nvml_min_free=min((r[2] for r in window),default=None),
                       samples=len(window),max_gap_s=gap,job=job,monitor=name)


if __name__=='__main__':
    results = list(summarize(list(map(Path,sys.argv[1:]))))
    writer = csv.DictWriter(sys.stdout,results[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
