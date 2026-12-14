"""CPU-only regeneration of the row-normalized random controls, no image access."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch


def digest(bank,defs):
    raw = np.asarray(bank,dtype='<f4').tobytes()+np.asarray(defs,dtype='<i8').tobytes()
    return hashlib.sha256(raw).hexdigest()


def regenerate(folder):
    torch.set_num_threads(1)
    result = {}
    for seed in range(200,220):
        file = folder/f'control_cifar_hl_{seed}.json'
        source = json.loads(file.read_bytes())
        generator = torch.Generator().manual_seed(seed)
        bank = torch.randn(16,2,generator=generator)*(1.3/math.sqrt(2))
        defs = (.1*torch.randn(8,2,2,16,generator=generator)).argmax(-1)
        actual = torch.tensor(source['bank'])
        normalized = bank.clone()
        normalized *= actual.norm(dim=-1,keepdim=True)/bank.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        result[str(seed)] = dict(defs=defs.tolist(),raw=bank.tolist(),scaled=normalized.tolist(),
                                 source_hash=digest(actual,source['defs']))
    return dict(torch=str(torch.__version__),seeds=result)


def verify(root,record):
    def lengths(x):
        return np.linalg.norm(np.asarray(x,dtype=np.float64),axis=1)
    totals = {}
    for seed,values in record['seeds'].items():
        source = json.loads((root/'libraries'/f'control_cifar_hl_{seed}.json').read_bytes())
        assert values['source_hash']==digest(source['bank'],source['defs'])
        err = abs(lengths(values['scaled'])-lengths(source['bank'])).max()
        assert err<1e-6
        totals[int(seed)] = dict(norm_error=float(err),
            rms=digest(values['scaled'],values['defs']),
            rms_defs=digest(values['scaled'],source['defs']),
            random_defs=digest(source['bank'],values['defs']))
    counts = {m:0 for m in ('rms','rms_defs','random_defs')}
    checks = counts.copy()
    with gzip.open(root/'logs.jsonl.gz','rt') as f:
        for r in map(json.loads,f):
            m = r['method']
            if m in counts:
                checks[m] += 1
                counts[m] += int(totals[r['seed']][m]==r['library_hash'])
    assert all(n==400 for n in checks.values())
    return dict(torch=record['torch'],max_norm_error=max(z['norm_error'] for z in totals.values()),
                matches=counts,checked=checks)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('libraries',type=Path)
    p.add_argument('record',type=Path)
    p.add_argument('--verify',action='store_true')
    a = p.parse_args()
    if a.verify:
        print(json.dumps(verify(a.libraries.parent,json.loads(a.record.read_bytes())),indent=2))
    else:
        a.record.write_text(json.dumps(regenerate(a.libraries),separators=(',',':'))+'\n')
