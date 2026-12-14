"""Exploratory extension after the primary lock: transfer only the small CIFAR library."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from confirm_gpu import MAIN, ROOT, adapt, selected


def plan():
    cfg = selected()
    assert (cfg['W'],cfg['L'],cfg['K'],cfg['M']) == (64,8,16,8)
    for seed in range(200,205):
        for mode in ('own','shared'):
            for m in MAIN:
                if mode=='shared' and m=='hl':
                    # HL under the common library is exactly the corresponding own run.
                    continue
                src = f'main_cifar_{m if mode=="own" else "hl"}_{seed}'
                for W in (128,256):
                    for L in (8,16):
                        family = f'direct_{mode}_{W}x{L}'
                        yield from adapt(family,dict(cfg,W=W,L=L),seed,m,src,(20,),3)
                for domain in ('mnist','fashion'):
                    family = f'direct_{mode}_idx'
                    yield from adapt(family,cfg,seed,m,src,(50,),3,domain=domain)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root):
    main = root/'main'/'libraries'
    direct = root/'direct'
    expected = {j['id']:j for j in plan()}
    hashes = {}
    for j in expected.values():
        key = j['source']
        if key not in hashes:
            filename = key+'.json'
            hashes[key] = digest(main/filename)
            assert hashes[key]==digest(direct/'libraries'/filename)
    grouped = defaultdict(list)
    with gzip.open(direct/'logs.jsonl.gz') as f:
        for line in f:
            row = json.loads(line)
            cfg = row['config']
            assert all(cfg[k]==v for k,v in expected[cfg['id']].items())
            assert row['library_hash'] and not cfg.get('pretrain')
            grouped[cfg['family'],row['dataset'],row['method']].append(row['acc'])
    return dict(library_sha256=hashes,mean_pct={'/'.join(k):100*mean(v) for k,v in grouped.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--audit',action='store_true')
    args = p.parse_args()
    if args.audit:
        print(json.dumps(audit(ROOT),indent=1))
    else:
        jobs = list(plan())
        assert len(jobs)==len(set(j['id'] for j in jobs))==630
        Path('direct.json').write_text(json.dumps(jobs,indent=1)+'\n')
