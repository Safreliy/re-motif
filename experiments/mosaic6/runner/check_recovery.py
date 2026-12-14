"""Audit the one interrupted K100 job in the operator W. No predictions exported."""
import hashlib,json
from pathlib import Path
from collections import Counter
from zipfile import ZipFile

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def check():
    group='m100s16'
    old=Path('interruption/raw')
    plan=Path(group+'.plan')
    receipt=read(plan.with_suffix('.done'))
    prior=read(Path('interruption/m100s16.pid.json'))
    failed=read(Path('interruption/retry/m100s16.failed'))
    assert receipt['code']==0 and failed['code']==1
    assert (sha(plan)==read(Path('lock.json'))['plans'][plan.name]==receipt['sha256']
            ==failed['sha256']==prior['sha256'])
    assert prior['start']<failed['start']<failed['end']<receipt['start']
    jobs=read(plan)['jobs']
    names={r['name'] for r in jobs}
    assert len(names)==len(jobs)==72
    for ext in ('pt','npz','json'):
        assert {q.with_suffix('').as_posix() for q in Path(group).glob('*.'+ext)}==names
    old_hashes={q.name:[q.stat().st_size,sha(q)] for q in sorted(old.iterdir()) if q.is_file()}
    stats=Counter()
    checks=[]
    for job in jobs:
        name=job['name']
        record=read(Path(name+'.json'))
        assert all(record[key]==value for key,value in job.items())
        assert record['parent_sha']==sha(Path(job['parent']+'.pt'))
        stats['parents']+=1
        for ext in ('json','pt','npz'):
            path=Path(name+'.'+ext)
            assert path.stat().st_mtime>=receipt['start']-1, path
            stats['fresh_'+ext]+=1
            if ext!='json':
                assert sha(path)==record[ext+'_sha']
            oldpath=old/path.name
            if not oldpath.exists():
                continue
            stats['prior_'+ext]+=1
            if ext=='json':
                try:
                    prior_data=read(oldpath)
                except (ValueError,UnicodeError):
                    checks.append([path.name,'invalid json',not any(oldpath.read_bytes())])
                    continue
                for key in ['parent_sha','pt_sha','npz_sha','batch_sha','support_sha','head_sha','aug_sha']:
                    assert prior_data[key]==record[key]
                stats['matching_json_digests']+=1
            elif sha(oldpath)==sha(path):
                stats['identical_'+ext]+=1
            else:
                checks.append([path.name,'different binary',not any(oldpath.read_bytes())])
    package=Path('publication')/(group+'.zip')
    assert sha(package)==read(package.with_suffix('.receipt'))['zip']
    with ZipFile(package) as z:
        out={key:hashlib.sha256(z.read(key)).hexdigest() for key in z.namelist()
             if key.endswith(('scores.jsonl.gz','classes.jsonl.gz','rows.jsonl.gz','artifacts.json.gz'))}
    return dict(group=group,plan_sha=sha(plan),prior=prior,retry=failed,complete=receipt,
                counts=stats,exceptions=checks,published=out,archived=old_hashes)

if __name__=='__main__':
    report=check()
    Path('interruption/check.json').write_text(json.dumps(report,indent=1))
    print(report['counts'],report['exceptions'])
