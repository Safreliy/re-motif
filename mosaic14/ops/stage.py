"""Materialize the measured runtime from the merged repository, without data."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
HISTORICAL={'train.py':'token_train.py','adaptive.py':'adaptive_rms.py','wall_train.py':'wall_train.py'}
CORE=('model.py','hierarchy.py','adaptive.py','heterogeneous.py','evolution.py',
      'train.py','wall_train.py','data.py','seal.py','local_bpe.py','freeze.py','reveal.py',
      'b_probe.py','profile_adaptive.py','bench/__init__.py','bench/__main__.py','bench/kv.py','bench/latency.py')


def stage(out,source):
    hashes=json.loads((BASE/'raw/host-1797419662.json').read_text())['source_sha256']
    pending={}
    extra=json.loads((BASE/'ops/probe_sha256.json').read_text())
    hashes.update(extra)
    for name in (*CORE,*(k.removeprefix('src/') for k in extra)):
        rel='src/'+name
        src=BASE/'ops'/'versions'/HISTORICAL[name] if name in HISTORICAL else source/name
        if hashlib.sha256(src.read_bytes()).hexdigest()!=hashes[rel]:
            raise ValueError(f"runtime mismatch {src} expected {hashes[rel]}")
        pending[rel]=src
    for p in (BASE/'ops').glob('*'):
        if p.suffix in ('.py','.ps1'):
            pending['ops/'+p.name]=p
    for p in (BASE/'ops/replica').glob('*'):
        if p.suffix in ('.py','.json'):
            pending['ops/replica/'+p.name]=p
    out.mkdir(parents=True,exist_ok=False)
    for rel,src in pending.items():
        path=out/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,path)
    return len(pending)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,default=BASE)
    a=p.parse_args()
    print('files staged',stage(a.out,a.source))
