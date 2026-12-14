"""Run in runs/. Compare b50 with a22/b10 and audit the sealed confirmation grid."""
from pathlib import Path
import json, hashlib
from queue_final import MATRIX,build,branches


def load(f):
    return json.loads(Path(f).read_bytes())


def verify_record(job,record):
    assert all(record[k]==v for k,v in job.items())
    assert len(record['lineage'])==2
    for block in record['lineage']:
        assert block['cuda_rng'][0]==block['cuda_rng'][1]
    assert record['first_step']==0
    assert record['steps']==3000


def repeat(job,record):
    b=job['bank']
    stem=job['id'].rsplit('_',1)[0]
    f=Path('a22' if job['spatial'] else 'b10')/(stem+str(b)+'.json')
    first=load(f)
    columns=['final_sha','map_sha','sampled_sha','aug_sha','head_sha','images']
    checks={k:record[k]==first[k] for k in columns}
    def history(r):
        return [{k:v for k,v in row.items() if k!='time'} for row in r['history']]
    checks['history']=history(record)==history(first)
    for i,(new,old) in enumerate(zip(record['lineage'],first['lineage']),1):
        for k in ('before_sha','after_sha','definitions','accepted','trials','uses','removals','before','after'):
            checks[f'gen{i}_{k}']=new[k]==old[k]
    return dict(origin=f.as_posix(),resumed=first['first_step'],checks=checks)


def reconcile():
    lock=load('b50.lock.json')
    plan=load('b50.plan')
    assert plan['jobs']==list(branches(64,True))
    q=load('q01.plan')
    assert q['jobs']==list(build('b50','confirm',100,MATRIX))
    assert len(q['jobs'])==120
    assert q['deterministic'] and plan['deterministic'] and q['splits']==plan['splits']
    assert 'test_sha256' not in q
    assert q['expected_sha']=={k:v for k,v in lock.items() if not k.startswith('h01/')}
    assert len([k for k in lock if k.endswith('.pt')])==30
    results={}
    total=repeat_time=0.
    streams={}
    for job in plan['jobs']:
        path='b50/'+job['id']
        f=path+'.pt'
        record=load(path+'.json')
        verify_record(job,record)
        assert lock[f]==record['pt_sha']==hashlib.sha256(Path(f).read_bytes()).hexdigest()
        total+=record['seconds']
        b=job['bank']
        signature=tuple(record[k] for k in ('sampled_sha','aug_sha','head_sha'))
        assert streams.setdefault(b,signature)==signature
        if b<=2:
            repeat_time+=record['seconds']
            results[path]=repeat(job,record)
    assert len(results)==12
    return dict(seconds=total,repeated_seconds=repeat_time,novel_seconds=total-repeat_time,repeats=results)


if __name__=='__main__':
    audit=reconcile()
    Path('b50.compare.json').write_text(json.dumps(audit,indent=2))
    errors=[(job,key) for job,row in audit['repeats'].items() for key,v in row['checks'].items() if not v]
    print('seconds total, repeated:',audit['seconds'],audit['repeated_seconds'])
    assert not errors,errors
    print('20 PT hashes verified, 12 exact repeats. q01 matches 120 jobs.')
