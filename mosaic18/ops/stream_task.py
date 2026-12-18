"""Submit a single transport-assisted task, no implicit phase transitions."""
from pathlib import Path
import argparse
import json
from eval_task import make_task


def task(stage, digest):
    if stage == 'smoke':
        job = dict(id='eval_smoke',args=['smoke','runs',r'D:\MosaicXV\extended'])
    else:
        job = make_task(Path('mosaic18/runs'),stage,digest)
        if stage != 'weights':
            job['args'] = job['args'][2:]
    if stage != 'weights':
        job['args'] = ['return18.py', *job['args']]
    job['args'] += ['--stdin','b180712']
    job['gib'] = .06
    return job


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['smoke','weights','dev','sealed'])
    p.add_argument('digest', nargs='?', default='')
    a = p.parse_args()
    print(json.dumps([task(a.stage,a.digest)]))
