"""Report complete series costs (including cache fill) and exact FP32 equivalence."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


def summarize(rows):
    by_series=defaultdict(dict)
    failures={}
    for row in rows:
        sample=row['mode'],row['index'],row['task']
        k=row['k']
        assert k not in by_series[sample]
        versions={r['strategy']:r for r in row['records']}
        assert sorted(versions)==['baseline','cache','host']
        by_series[sample][k]=versions
        for key,r in versions.items():
            ref=versions['baseline']
            diff=[field for field in ('scores','winner','map_sha','head_sha','logits_sha','labels_sha')
                  if ref[field]!=r[field]]
            if diff:
                failures.setdefault((row['mode'],key),[]).append(dict(sample=sample,k=k,fields=diff))
    assert len(by_series)==200
    groups=defaultdict(list)
    for (mode,index,task),runs in by_series.items():
        assert list(runs)==[100,20,5]
        for strategy in ('baseline','host','cache'):
            times=[r[strategy]['seconds'] for r in runs.values()]
            assert all(t>0 for t in times)
            groups[mode,strategy].append(times)
    result=[]
    for (mode,strategy),values in sorted(groups.items()):
        assert len(values)==100
        errors=failures.get((mode,strategy),[])
        baseline=groups[mode,'baseline']
        for name,idx in [('first',[0]),('repeat20',[1]),('repeat5',[2]),('complete',[0,1,2])]:
            sec=[sum(r[j] for j in idx) for r in values]
            ref=[sum(r[j] for j in idx) for r in baseline]
            result.append(dict(mode=mode,strategy=strategy,part=name,n=len(values),
                               equivalent=not errors,mismatched_runs=len(errors),
                               example=errors[0] if errors else None,
                               seconds=sum(sec),median_ms=1000*statistics.median(sec),
                               speedup=sum(ref)/sum(sec),
                               median_paired_speedup=statistics.median(a/b for a,b in zip(ref,sec))))
    return result


if __name__=='__main__':
    rows=json.loads((ROOT/'z60/prefix.json').read_bytes())
    (ROOT/'compiler.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')
