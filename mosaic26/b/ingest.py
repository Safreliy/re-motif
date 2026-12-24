"""Cross-check operator receipt with raw training log before storing it."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from .ledger import read,require
from .extension import lock


def verify(log,receipt,manifest,main,series="central"):
    run=read(log,main=main,series=series)
    verify_outputs(log,receipt,manifest,run['log_sha'],run['weights'])
    return run


def verify_outputs(log,receipt,manifest,log_sha,weights):
    rec=json.loads(receipt.read_bytes())
    job=json.loads(manifest.read_bytes())
    require(sha256(manifest.read_bytes()).hexdigest()==rec['manifest_sha256'],'manifest digest')
    require(rec['status']=='passed' and rec['returncode']==0 and not rec['missing_outputs'],'status')
    require(job['argv']==rec['argv'] and job['code_sha']==rec['code_sha'],'invocation')
    files=rec['outputs_sha256']
    def fetch(name):
        found=[files[k] for k in job['outputs'] if Path(k).name==name]
        require(len(found)==1,name)
        return found[0]
    require(fetch(log.name)==log_sha,'raw log')
    require(fetch(log.with_suffix('.pt').name)==weights,'checkpoint')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',type=Path)
    p.add_argument('log',type=Path)
    p.add_argument('--store',help='job ID to store in b/main, otherwise verify only')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--series',default='central',choices=['central','scale','time','ideal','executed','extension'])
    a=p.parse_args()
    run=verify(a.log,a.job/'gpu.receipt.json',a.job/'job.json',not a.pilot,a.series)
    if a.store and a.series in ('time','ideal'):
        from .direct import verify_direct
        verify_direct(a.store,run)
    if a.series=='extension':
        require(not a.pilot,'extension requires full training')
        selected=lock()
        require(run['id'] in ('abc',selected['winner']),'outside selected pair')
    if a.store:
        require(not a.pilot and re.fullmatch('[a-zA-Z0-9_-]+',a.store),'main job ID')
        root=Path(__file__).with_name('secondary' if run['id']=='abc_residual' else 'main')
        if a.series!='central':
            root=Path(__file__).with_name(a.series)
        dest=root/a.store/a.log.name
        for other in root.glob('*/*.jsonl'):
            if other==dest:
                continue
            existing=read(other,series=a.series)
            def identity(r):
                return r['id'],r['seed'],r['config']['scale'],r['curve'][-1]['step']
            require(identity(existing)!=identity(run) and existing['weights']!=run['weights'],'duplicate')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            require(dest.read_bytes()==a.log.read_bytes(),'conflicting log')
        else:
            with dest.open('xb') as f:
                f.write(a.log.read_bytes())
    print(run['id'],run['seed'],run['weights'],run['curve'][-1])
