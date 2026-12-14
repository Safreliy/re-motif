"""Rebuild both frozen comparisons from source, without copying any fitted models."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fields(path):
    import torch
    record=read(path.with_suffix('.json'))
    assert record['sha256']==digest(path)
    model=torch.load(path,map_location='cpu',weights_only=True)
    assert set(model)==({'lib','w'} if record['method']=='source' else {'lib','w','map','head'})
    out={}
    for name,value in model.items():
        if torch.is_tensor(value):
            assert value.dtype==torch.float32 and torch.isfinite(value).all()
            out[name]=sha256(value.contiguous().numpy().tobytes()).hexdigest()
        else:
            out[name]=canonical(value)
    if record['method']=='source':
        out['log']=canonical(record['log'])
    else:
        scores=record['log']['correct']
        assert len(scores)==32 and scores.index(max(scores))==record['log']['winner']
        out.update(scores=canonical(scores),winner=canonical(record['log']['winner']),pred=canonical(record['pred']))
        assert len(record['pred'])==record['n']
    return record['sha256'],out,record


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def compare(original,clean,output,plans):
    import runner
    mismatch=[]
    same=answers=0
    raw=[]
    for name in plans:
        plan=read(clean/(name+'.plan'))
        assert len(plan['jobs'])==(540 if name.startswith('t') else 10)
        for i,job in enumerate(plan['jobs']):
            path=f'{name}/{i:05d}.pt'
            a,x,old=fields(original/path)
            b,y,new=fields(clean/path)
            assert old['checkpoint']==new['checkpoint']==path
            assert all(old[k]==new[k]==v for k,v in job.items())
            assert x.keys()==y.keys()
            answers+=new.get('n',0)
            same+=int(a==b)
            changed=[k for k in x if x[k]!=y[k]]
            if changed:
                mismatch.append(dict(id=path,changed=changed))
            row=dict(id=path,sha256=[a,b],fields={k:[x[k],y[k]] for k in x},differences=changed)
            runner.save(output/f'{len(raw):05d}.json',row)
            raw.append(json.dumps(new,separators=(',',':')))
    (output/'rerun.jsonl').write_text(''.join(line+'\n' for line in raw),encoding='ascii',newline='\n')
    return dict(records=len(raw),answers=answers,content_diffs=mismatch,pt_identical=same)


def run(config):
    import runner
    original=Path.cwd()
    import platform,torch
    env=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),platform=platform.platform())
    output=Path(config['root'])
    clean=original.parent/config['directory']
    assert clean.name=='mosaic4-958a5278-clean' and clean.parent==original.parent and clean!=original
    plans=['f01','h01','t100','t200']
    expected=config['inputs']
    assert set(p.name for p in clean.iterdir())==set(expected)
    for key,val in expected.items():
        assert digest(clean/key)==val,key
    # The second archive is already read from its original sibling by gpu_check.py.
    shutil.copyfile(original/'cifar-10-binary.tar.gz',clean/'cifar-10-binary.tar.gz')
    assert digest(clean/'cifar-10-binary.tar.gz')=='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'
    assert digest(clean.parent/'mosaic3-02c9c8d7/data/cifar-100-binary.tar.gz')=='58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec'
    windows=[]
    deadline=read(original/'runner.json')['deadline']
    for name in plans:
        start=time.time()
        assert not (clean/name).exists()
        with (output/(name+'.log')).open('wb') as log:
            subprocess.run([sys.executable,'-E','-B','-u','trainer.py',name+'.plan'],cwd=clean,
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(480,deadline-start-30))
        windows.append(dict(name=name,start=start,end=time.time()))
        runner.save(output/'windows.json',windows)
    result=compare(original,clean,output,plans)
    result.update(inputs=expected,windows=windows,environment=env)
    return result


def prepare(code,raw,dest):
    expected={name:sha for sha,name in map(str.split,(raw/'gpu.sha256').read_text().splitlines()) if not name.endswith('.pt')}
    assert len(expected)==11
    expected['test.json']='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086'
    for key,val in expected.items():
        assert digest(code/key)==val,key
    for name in ('f01','h01','t100','t200'):
        fn=name+'.plan'
        expected[fn]=read(raw/(name+'.done'))['sha256']
        assert digest(raw/fn)==expected[fn]
        shutil.copyfile(raw/fn,code/fn)
    assert set(p.name for p in code.iterdir())==set(expected)
    config=dict(root='ze0',directory='mosaic4-958a5278-clean',inputs=expected)
    dest.write_text(json.dumps(dict(manifest=expected['manifest.json'],prefix=config,jobs=[])))


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
