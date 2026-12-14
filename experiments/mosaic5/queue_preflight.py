"""Build or audit a clean execution directory from an integrated checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from queue_stages import describe, digest

ROOT=Path(__file__).resolve().parents[2]
CODE=ROOT/'experiments/mosaic5'
DOC=ROOT/'docs/mosaic5'
RUNS=CODE/'runs'
LOCK='852aaa645e148ae8644d392efb6b35aeb7e893a415439c05881c2509025e6f03'
STAGES='4c85c77790f7c55df766449fc1aa703fe7926f18dcfafe31507853e6172b55e1'
FREEZE='f8ab9eb6868ced44ab912c39b75be9d739873bae'


def check(dest,phase,copy=False):
    if copy and dest.exists() and any(dest.iterdir()):
        raise ValueError('use an empty destination')
    def install(source,name,checksum=None):
        if copy:
            f=dest/name
            f.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,f)
        f=dest/name
        if not f.is_file() or (checksum and hashlib.sha256(f.read_bytes()).hexdigest()!=checksum):
            raise ValueError(f'input missing or SHA mismatch: {name}')
        return f
    lock=json.loads(install(RUNS/'b50.lock.json','b50.lock.json',LOCK).read_bytes())
    stages=json.loads(install(RUNS/'stages.json','stages.json',STAGES).read_bytes())
    assert stages==describe()
    for name,checksum in lock.items():
        if name.startswith('b50/'):
            source=RUNS/name
        elif name.startswith('h01/'):
            source=ROOT/'docs/mosaic4/raw'/name
        elif (CODE/name).is_file():
            source=CODE/name
        else:
            source=ROOT/'experiments/mosaic4'/name
        install(source,name,checksum)
    for file in ('queue_launch.ps1','queue_status.py'):
        install(CODE/file,file)
    plans=list(stages) if phase=='test' else ['q01']
    for name in plans:
        p=install(RUNS/(name+'.plan'),'plans/'+name+'.plan')
        meta=json.loads(p.read_bytes())
        assert meta['deterministic']
        assert all(lock[k]==v for k,v in meta['expected_sha'].items())
        if phase=='test':
            assert meta['freeze_commit']==FREEZE
            assert stages[name]['sha256']==digest(meta['jobs'])
            install(DOC/'test.json','test.json',meta['test_sha256'])
        else:
            assert 'test_sha256' not in meta
            assert hashlib.sha256(p.read_bytes()).hexdigest()=='3e4d78c3a2b6da5ea692de5ed9364343b04afc77c6f8a96823101e4411d01548'
        install(DOC/'splits.json','splits.json',meta['splits'])
    print(phase,len(lock),'locked files,',len(plans),'plans OK')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['confirm','test'])
    p.add_argument('dest',type=Path)
    p.add_argument('--copy',action='store_true')
    a=p.parse_args()
    check(a.dest,a.phase,a.copy)
