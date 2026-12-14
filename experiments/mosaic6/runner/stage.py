"""Materialize the frozen W/ tree from the merged checkout. Copy only approved inputs."""
import argparse
from pathlib import Path
import shutil,sys,json,zipfile
from bank_plans import digest
from release import ROOT,RESULTS,create

def source(key):
    v6=ROOT/'experiments/mosaic6'
    if key in ('data.py','controls.py','queue_runner.py','queue_launch.ps1'):
        return ROOT/'experiments/mosaic5'/key
    if key in ('splits.json','test.json'):
        return ROOT/'docs/mosaic5'/key
    if key in ('diagnose.py','latency.py'):
        return v6/'diagnostics'/key
    if key=='official_probe.py':
        return v6/'model'/key
    if '/' in key:
        return v6/key
    return v6/'runner'/key

def stage(out,official):
    lock=(RESULTS/'lock.json').read_bytes()
    spec=json.loads(lock)
    out.mkdir(parents=True,exist_ok=True)
    if official:
        assert (out/'lock.json').read_bytes()==lock
        path=source('test.json')
        assert digest(path.read_bytes())==spec['test_sha']
        shutil.copyfile(path,out/'test.json')
        return
    assert not any(out.iterdir()),'use a fresh W'
    for k in [*spec['sources'],'queue_launch.ps1','campaign_launch.ps1','collect.py']:
        target=out/k
        target.parent.mkdir(exist_ok=True,parents=True)
        original=source(k)
        if k in spec['sources']:
            assert digest(original.read_bytes())==spec['sources'][k],k
        shutil.copyfile(original,target)
    plans=out/'plans'
    create(plans,spec['primary'],spec['secondary'])
    assert (plans/'lock.json').read_bytes()==lock
    (out/'lock.json').write_bytes(lock)
    shutil.copyfile(plans/'schedule.zip',out/'schedule.zip')
    with zipfile.ZipFile(out/'initial.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for k in spec['source_prereqs']:
            z.write(plans/k,k)
    print('verified',digest(lock),len(spec['plans']),'plans')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('W',type=Path)
    parser.add_argument('--official',action='store_true')
    args=parser.parse_args()
    stage(args.W,args.official)
