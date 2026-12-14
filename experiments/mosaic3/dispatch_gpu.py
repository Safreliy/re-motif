"""Run a deadline-bounded, hashed sequence under launch_gpu.ps1, independently of SSH."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def verify(path, reference):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=reference:
        raise RuntimeError('SHA-256 mismatch: '+str(path))


def dispatch(run):
    plan = json.loads(Path(run+'.plan.json').read_bytes())
    start = time.time()
    end = plan['deadline']
    assert 0 < end-start <= 4*3600
    print('Dispatcher',os.getpid(),start,end,flush=True)
    for filename,sha in plan['code'].items():
        verify(filename,sha)
    for name,sha in plan['queues'].items():
        assert re.fullmatch('[a-z0-9_]+',name)
        verify(name+'.json',sha)
    for name,sha in plan['queues'].items():
        if Path(run+'.stop').exists() or time.time()>=end:
            break
        queue = Path(name+'.json')
        verify(queue,sha)
        for filename,digest in plan['code'].items():
            verify(filename,digest)
        root = Path(name)
        args = [sys.executable,'-u','train.py',str(queue),'--out',name+'/logs','--limit',str(end-15)]
        if plan.get('freeze'):
            args += ['--freeze',plan['freeze']]
        print('Starting',name,time.time(),flush=True)
        with Path(run+'_'+name+'.log').open('xb') as f:
            with subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT) as child:
                print('Trainer',child.pid,flush=True)
                try:
                    code = child.wait(timeout=max(1,end-time.time()))
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                    raise
                if code:
                    raise RuntimeError(f'{name} exit {code}')
        subprocess.run([sys.executable,'-u','pack_gpu.py',name,str(queue)],check=True,timeout=120)
        print('Finished',name,time.time(),flush=True)
    print('Done',time.time(),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    dispatch(args.run)
