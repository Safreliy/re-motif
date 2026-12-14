"""Construct a fresh import directory from four immutable Git snapshots.

Only selected runtime files, train support indices and previously published
b50 source banks are installed. No target queries or target weights are copied.
"""
from pathlib import Path
import json,hashlib,subprocess,sys
from queue_plan import plan,SPLITS
from queue_stages import describe,digest


def rev(name):
    return subprocess.check_output(['git','rev-parse',name+'^{commit}'],text=True).strip()


def blob(commit,path):
    return subprocess.check_output(['git','show',f'{commit}:{path}'])


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(folder):
    here=Path(__file__).resolve().parent
    runs=here/'runs'
    refs=[rev(k) for k in ('1f85d5a3','040ac3ff','5fe3c04f','b25d24d0')]
    iv=rev('9c40b96b')
    freeze=rev('f8ab9eb6868ced44ab912c39b75be9d739873bae')
    sealed=blob(freeze,'docs/mosaic5/freeze.md').decode()
    lock=json.loads((runs/'b50.lock.json').read_bytes())
    keys={f:h for f,h in lock.items() if f.endswith('.py')}
    assert len(keys)==16
    keys['splits.json']=SPLITS
    keys.update({f:h for f,h in lock.items() if f.startswith('b50/') and f.endswith(('_0.pt','_1.pt','_2.pt'))})
    for f in ['b50.lock.json','stages.json']:
        assert sha((runs/f).read_bytes())+'  '+f in sealed
    folder.mkdir(parents=True,exist_ok=False)
    sources={}
    files={}
    for fn,h in keys.items():
        if fn.startswith('b50/'):
            ref,path=refs[1],'experiments/mosaic5/runs/'+fn
        elif fn=='splits.json':
            ref,path=refs[2],'docs/mosaic5/'+fn
        elif fn=='data.py':
            ref,path=refs[2],'experiments/mosaic5/'+fn
        elif fn.startswith(('growth','model')):
            ref,path=refs[0],'experiments/mosaic5/'+fn
        elif fn in ('trainer.py','controls.py','queue_runner.py','telemetry_check.py'):
            ref,path=refs[1],'experiments/mosaic5/'+fn
        else:
            ref,path=iv,'experiments/mosaic4/'+fn
        raw=blob(ref,path)
        assert sha(raw)==h,(fn,ref,path)
        target=folder/fn
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
        sources[fn]=dict(commit=ref,path=path,sha256=h)
        files[fn]=h
    assert len(files)==29
    script='queue_replica.py'
    raw=(here/script).read_bytes()
    (folder/script).write_bytes(raw)
    files[script]=sha(raw)
    manifest=dict(integrated_snapshots=refs,iv=iv,freeze=freeze,inputs=sources,driver=files[script])
    (runs/'replica-build.json').write_text(json.dumps(manifest,indent=2))
    source_plan=json.loads((runs/'b50.plan').read_bytes())
    assert sha((runs/'b50.plan').read_bytes())==json.loads((runs/'b50.done').read_bytes())['sha256']
    stages=describe()
    for i in range(5):
        jobs=[j for j in source_plan['jobs'] if j['bank']==i]
        assert len(jobs)==4
        settings=dict(entry='replica/queue_replica.py',files=files,deterministic=True)
        plan(str(runs/f'r0{i}'),[],replicate=jobs,**settings)
        original=f't100m{i}'
        jobs=json.loads((runs/(original+'.plan')).read_bytes())['jobs']
        assert stages[original]['sha256']==digest(jobs)
        for j in jobs:
            assert j.pop('split')=='test'
            if i>=3:
                j['source']=j['source'].replace('b50/',f'r0{i}/')
        plan(str(runs/f'r1{i}'),[],replicate=jobs,**settings)
    print('Verified',len(keys),'frozen inputs. No query index copied.')


if __name__=='__main__':
    build(Path(sys.argv[1]))
