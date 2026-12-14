"""Recompute p11 decision from individual synchronized timings in microseconds."""
from statistics import median
from pathlib import Path
import sys
import json
from audit_splits import manifest, require


def audit(root):
    ids=[i for group in manifest()['tasks']['c00']['fit'] for i in group][:512]
    lock=json.loads((root/'b50.lock.json').read_bytes())
    out={}
    for m in ('static','frequency'):
        name=f's_{m}_0'
        d=json.loads((root/'p11'/(name+'.json')).read_bytes())
        require(d['source_sha']==lock['b50/'+name+'.pt'] and d['fit_ids']==ids,'source mismatch')
        require([x['n'] for x in d['batches']]==[1,512], 'batch sizes')
        rows=[]
        for batch in d['batches']:
            require(batch['warmup']==10 and batch['repeats']==3 and batch['count']==50,'schedule')
            require(batch['exact'] and batch['max_abs']==batch['changed']==0,'prediction drift')
            storage=batch['after_cache_bytes']-batch['before_cache_bytes']
            require(storage==batch['storage_bytes']==6*64*64*9*4,'cache size')
            times={}
            for r in batch['runs']:
                key=r['mode'],r['rep']
                values=r['raw_us']
                require(key not in times and len(values)==50 and min(values)>0,'timings')
                times[key]=median(values)
                require(times[key]==r['us'],'series median')
            require(len(times)==6,'missing series')
            a,b=(median(times[k,i] for i in range(3)) for k in ('online','cached'))
            f=(a-b)/a
            require((a,b,f)==(batch['online_us'],batch['cached_us'],batch['fraction_saved']),'summary')
            rows.append(dict(batch=batch['n'],online_us=a,cached_us=b,fraction_saved=f,cache_bytes=storage,
                             criterion=f>.5 if batch['n']==1 else f<.5))
        passed=all(x['criterion'] for x in rows)
        require(passed==d['meets_thresholds'],'decision')
        out[m]=dict(measurements=rows,passed=passed)
    return out


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
