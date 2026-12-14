"""Technical repeats after the complete sweep. No changes to the scientific plans."""
from pathlib import Path
import hashlib, json, shutil, subprocess, sys, time
from zipfile import ZipFile
from queue_runner import save

LOCK = '5842128e69c6e8223837f317f564c5529ea4667e5dd200a989b8dd539d1cd672'
SEED_BLOCK = ('ms', 'm20s', 'm100s')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def prepare(original, target):
    assert sha(original/'lock.json') == LOCK
    lock = read(original/'lock.json')
    target.mkdir()
    for name, expected in {**lock['sources'], 'lock.json':LOCK, 'test.json':lock['test_sha']}.items():
        dst = target/name
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(original/name,dst)
        assert sha(dst)==expected, name
    return lock

def distinguish(path, other):
    """Run only on byte inequality. Do not infer numerical inequality from serialization."""
    import numpy as np
    diffs = []
    def compare(a,b,key):
        if isinstance(a,dict):
            if a.keys()!=b.keys():
                diffs.append([key,'keys'])
            for name in a:
                if name in b:
                    compare(a[name],b[name],key+'/'+str(name))
        elif isinstance(a,(tuple,list)):
            if len(a)!=len(b):
                diffs.append([key,'length'])
            for i,(x,y) in enumerate(zip(a,b)):
                compare(x,y,key+'/'+str(i))
        elif hasattr(a,'shape'):
            x,y = np.asarray(a),np.asarray(b)
            if x.shape!=y.shape or x.dtype!=y.dtype:
                diffs.append([key,'shape/dtype'])
            elif not np.array_equal(x,y):
                info=dict(count=int((x!=y).sum()),max_abs=float(np.max(np.abs(x.astype(float)-y))))
                if key.startswith('/logits'):
                    info['changed_predictions']=int((x.argmax(-1)!=y.argmax(-1)).sum())
                diffs.append([key,info])
        elif a!=b:
            diffs.append([key,'value'])
    if path.suffix=='.pt':
        import torch
        def load(p):
            return torch.load(p,map_location='cpu',weights_only=True)
        compare(load(path),load(other),'')
    else:
        with np.load(path,allow_pickle=False) as a, np.load(other,allow_pickle=False) as b:
            compare(dict(a),dict(b),'')
    return diffs

def compare_block(original, target, jobs):
    proof={}
    unequal={}
    for job in jobs:
        name=job['name']
        left,right=(read(d/(name+'.json')) for d in (original,target))
        for drop in ('seconds','times','peak','fit_s'):
            left.pop(drop,None)
            right.pop(drop,None)
        if left!=right:
            unequal[name+'.json'] = sorted(k for k in left.keys()|right.keys() if left.get(k)!=right.get(k))
        for ext in ('pt','npz'):
            key=ext+'_sha'
            if key not in left:
                continue
            file=name+'.'+ext
            a,b=original/file,target/file
            h1,h2=sha(a),sha(b)
            assert h1==left[key] and h2==right[key]
            proof[file]=h2
            if h1!=h2:
                unequal[file]=dict(old=h1,new=h2,differences=distinguish(a,b))
    return dict(hashes=proof, unequal=unequal)

def execute(plan):
    cfg=read(plan)
    assert cfg['script']==sha(Path(__file__))
    assert Path('campaign_end.json').exists()
    original=Path.cwd()
    target=original.with_name(original.name+'-replica')
    lock=prepare(original,target)
    for key,h in lock['plans'].items():
        receipt=read(Path(key).with_suffix('.done'))
        assert receipt['code']==0 and receipt['sha256']==h
    report=dict(start=time.time(), lock=LOCK, destination=target.name, steps=[])
    with ZipFile('schedule.zip') as z:
        for seed in range(32):
            free=shutil.disk_usage(target).free
            plans=[f'{s}{seed:02}.plan' for s in SEED_BLOCK]
            estimated=sum(read(Path(p).with_suffix('.done'))['end']-read(Path(p).with_suffix('.done'))['start'] for p in plans)
            reserve=max(195,estimated*1.12+8)
            if free<2**31 or time.time()+reserve>cfg['deadline']:
                report.update(stop=dict(free=free,reserve=reserve,next_seed=seed))
                break
            for key in plans:
                p=target/key
                p.write_bytes(z.read(key))
                assert sha(p)==lock['plans'][key]
                entry=read(p)
                start=time.time()
                with p.with_suffix('.log').open('wb') as f:
                    proc=subprocess.Popen([sys.executable,'-u',entry['entry'],key],cwd=target,
                                          stdout=f,stderr=subprocess.STDOUT)
                    step=dict(plan=key,pid=proc.pid,start=start,sha256=sha(p))
                    save(plan.with_suffix('.current.json'),step)
                    while proc.poll() is None:
                        if time.time()>=cfg['deadline'] or Path('STOP').exists():
                            proc.kill()
                            proc.wait()
                            break
                        time.sleep(.25)
                step.update(end=time.time(),code=proc.returncode)
                if not proc.returncode:
                    step.update(compare_block(original,target,entry['jobs']))
                report['steps'].append(step)
                save(plan.with_suffix('.json'),report)
                print(key,proc.returncode,round(step['end']-start,3),len(step.get('unequal',{})),flush=True)
                assert not proc.returncode
    report['end']=time.time()
    save(plan.with_suffix('.json'),report)

if __name__=='__main__':
    if sys.argv[1]=='make':
        save(Path(sys.argv[2]),dict(entry='replica.py',script=sha(Path(__file__)),deadline=int(sys.argv[3])))
    else:
        execute(Path(sys.argv[1]))
