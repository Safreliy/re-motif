"""Aggregate synchronized partial-network timings without treating a forced token as generation."""
import csv,json,statistics,sys
from pathlib import Path
from collections import defaultdict

def rows(path):
    data=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert data[-1]['event']=='partial'
    groups=defaultdict(list)
    for x in data:
        if x['event']=='forced':
            assert x['seen']==x['context']+8
            groups[x['pid'],x['context'],x['chunk']].append(x)
    for (pid,n,chunk),records in groups.items():
        assert [x['rep'] for x in records]==list(range(-1,len(records)-1))
        measured=records[1:]
        yield [path.stem,pid,n,chunk,len(measured),
               *[statistics.median(x[k] for x in measured) for k in ('prefill','step_ms')],
               *[max(x[k] for x in measured) for k in ('peak_allocated','peak_reserved','physical_used')],
               *[max(x['wddm'][k] for x in measured) for k in ('dedicated','shared')],
               *[max(x['cache_storage'].get(k,0) for x in measured) for k in ('cuda:0','cpu')]]

if __name__=='__main__':
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('run pid tokens chunk repeats prefill_s forced_step_ms peak_allocated_B peak_reserved_B physical_snapshot_max_B dedicated_snapshot_max_B shared_snapshot_max_B cache_cuda_B cache_cpu_B'.split())
    for file in sys.argv[1:]:
        writer.writerows(rows(Path(file)))
