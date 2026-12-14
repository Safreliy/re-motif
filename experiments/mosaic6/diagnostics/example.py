"""Check each use of one real coefficient along all valid spatial edges.

Use the first NC example under the registered selection rule. Sum full adjoints
on edges, then independently perturb a single shared coefficient in NumPy.
"""
from argparse import ArgumentParser
from base64 import b64decode
from pathlib import Path
from hashlib import sha256
import json

import numpy as np

from .analysis import close
from .audit import require, compare_nested
from .codec import decode
from .replay import forward, symmetric_slope
from .test_path import check


def choose(jobs):
    """First inherited Q, otherwise last task. The single-task resets have no history."""
    group=[r for r in jobs if r['config']['inner']=='silu' and r['task']!='c10all']
    ordered=sorted(group,key=lambda r:(r['task'],r['path']))
    for r in ordered:
        ancestor=r['defs'][r['trace']['focus']['root']]['born']
        if ancestor not in ('source',r['task']):
            return r
    # The frozen trace plan sorts NC before NR.
    return next(r for r in group if r['task']=='c19')


def sample(root):
    job=choose(json.loads((root/'trace.json').read_bytes())['jobs'])
    record=job['trace']
    focus=record['focus']
    blob=(root/record['archive']).read_bytes()
    require(sha256(blob).hexdigest()==record['sha256'],'wrong MVI1')
    model=decode(blob)
    task=job['task']
    sample=record['samples'][0]
    group=model['config']['group']
    pix=b64decode(sample['rgb'],validate=True)
    require(sha256(pix).hexdigest()==sample['rgb_sha256'],'wrong RGB')
    normalized=(np.frombuffer(pix,dtype=np.uint8).reshape(3,32,32)-127.5)/127.5
    cls=sample['cls']
    kernel=focus['kernel']
    coeff=sample['weight_index']
    idx=kernel*group*group*9+coeff
    out=dict(archive=record['sha256'],task=task,id=sample['id'],target=sample['truth'],
             cls=cls,focus=focus,index=coeff,value=float(model['state']['bank'].flat[idx]),cases={})
    for label in ('base','root','nested'):
        disabled=focus.get(label)
        ref=sample['logits'] if disabled is None else sample['variants'][label]
        js=check(blob,task,sample['rgb'],cls,kernel,coeff,disable=disabled)
        z,_=forward(model,task,normalized,disabled)
        slope=symmetric_slope(model,task,normalized,cls,'bank',idx,disable=disabled)
        close(z,ref,label+' vs GPU',tol=1e-4)
        close(z,js['logits'],label+' vs JS',tol=1e-10)
        close(slope,js['gradient'],label+' derivative',tol=1e-7)
        if disabled is None:
            close(slope,sample['slope'],'GPU derivative',tol=1e-4)
        out['cases'][label]=dict(disable=disabled,prediction=int(z.argmax()),logits=z.tolist(),
            calls=js['calls'],edges=js['edges'],reconstruction_gap=js['gap'],
            gradient=js['gradient'],central=slope)
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',default='experiments/mosaic6/results',type=Path)
    parser.add_argument('--check',type=Path)
    args=parser.parse_args()
    result=sample(args.root)
    if args.check:
        compare_nested(result,json.loads(args.check.read_bytes()))
        print('verified',result['archive'])
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
