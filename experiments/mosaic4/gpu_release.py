"""Gate timed repetitions on a completed calibration and an independent exact check."""
from pathlib import Path
import json
import subprocess
import sys
import time
import hashlib


def main():
    end=min(time.time()+1200,json.loads(Path('runner.json').read_bytes())['deadline'])
    while not Path('za0.done').exists():
        if time.time()>end or any(Path(p).exists() for p in ('STOP','z90.failed','za0.failed')):
            raise RuntimeError('Calibration not available')
        time.sleep(.5)
    done=json.loads(Path('za0.done').read_bytes())
    if done['code']!=0 or done['sha256']!=hashlib.sha256(Path('za0.plan').read_bytes()).hexdigest():
        raise ValueError('Wrong za0 plan')
    for script in ('gpu_deadline_limits.py','audit_limits.py'):
        subprocess.run([sys.executable,script,'.','.'],check=True)
    base=['za1','za2']
    following=sys.argv[1:]
    if following and following!=['zb0','zb1','zb2',*['zc'+str(i) for i in range(6)]]:
        raise ValueError('Unexpected plan order')
    for k in base+following:
        if Path(k+'.plan').exists() or not Path(k+'.ready').exists():
            raise RuntimeError('Check plan '+k)
    for k in base+following:
        Path(k+'.ready').rename(k+'.plan')
    print('Released',base+following)


if __name__=='__main__':
    main()
