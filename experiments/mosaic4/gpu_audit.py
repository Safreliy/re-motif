"""Audit registered plan bytes, timers, source references and payload sizes independently."""
import json
from collections import Counter
from pathlib import Path
import hashlib
import statistics
import sys
from gpu_confirm import queue
from gpu_plan import DIGEST


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root,require_all=True):
    jobs_done=0
    total_predictions=0
    groups={}
    all_keys=set()
    for name,jobs in queue():
        path=root/(name+'.jsonl')
        if not path.exists() and not require_all:
            continue
        plan=root/(name+'.plan')
        window=json.loads((root/(name+'.done')).read_bytes())
        assert sha(plan)==window['sha256'] and window['code']==0
        assert json.loads(plan.read_bytes())==dict(
            manifest=DIGEST,freeze_commit='805de88',jobs=jobs,
            test_sha256='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086')
        records=[json.loads(line) for line in path.read_text().splitlines()]
        assert len(records)==len(jobs)
        per_method=Counter()
        images=0
        for i,(row,job) in enumerate(zip(records,jobs)):
            assert all(row[k]==v for k,v in job.items())
            key=tuple(job[k] for k in ('method','task','k','seed','support'))
            assert key not in all_keys
            all_keys.add(key)
            assert row['split']=='test' and row['checkpoint']==f'{name}/{i:05d}.pt'
            assert row['n']==len(row['pred'])==(10000 if row['task']=='c10all' else 500)
            assert sum(row['log']['counts'])==((10 if row['task']=='c10all' else 5)*row['k'] or 49999)
            assert row['seconds']>=row['log']['fit_s']>0
            if 'source' in row:
                assert (root/row['source']).exists()
            if 'adapt' in row:
                scores=row['log']['correct']
                assert len(scores)==32 and scores.index(max(scores))==row['log']['winner']
            images+=row['n']
            per_method[row['method']]+=1
        groups[name]=dict(records=len(records),images=images,methods=dict(per_method),
                          seconds=window['end']-window['start'],
                          peak_bytes=max(r['log']['peak_bytes'] for r in records),
                          median_s=statistics.median(r['seconds'] for r in records),sha256=sha(path))
        jobs_done+=len(records)
        total_predictions+=images
    return dict(jobs=jobs_done,predictions=total_predictions,groups=groups)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),'--partial' not in sys.argv),indent=2))
