"""Replay modal and last maps from NPZ histories, without trainer or model code."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from audit_grid import BRANCHES, KEYS, load_grid, paired, pair_summary, require


@lru_cache(maxsize=16)
def bank(file):
    require(sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix('.json').read_bytes())['pt_sha'],file)
    return torch.load(file, map_location='cpu', weights_only=True)['hard']


def audit(root, original='a21', observe='a23', tail='a24'):
    original_grid = load_grid(root, original)
    observations = load_grid(root, observe)
    endings = load_grid(root, tail)
    diffs = []
    maps = []
    for branch in BRANCHES:
        for k in KEYS:
            st = original_grid[branch+'_st'][k]
            obs = observations[branch+'_observe'][k]
            endings_k = [endings[branch+'_'+mode][k] for mode in ('last','modal')]
            paired(st,obs,*endings_k)
            require(obs['job']['logits_sha']==st['job']['logits_sha'], 'original logits')
            require(obs['job']['map_sha']==st['job']['map_sha'], 'original map')
            with np.load(obs['path']) as f:
                hist=f['route_history']
            require(hist.shape[0]==80, 'missing history')
            diffs.append((hist[1:]!=hist[:-1]).sum(axis=0))
            maps.append(hist[39]!=hist[-1])
            # Counter.most_common breaks ties by insertion order, reverse time here.
            modal = np.array([Counter(row).most_common(1)[0][0] for row in
                              hist[39::-1].reshape(40,-1).T]).reshape(hist.shape[1:])
            for i,(row,ids) in enumerate(zip([obs,*endings_k],[hist[-1],hist[39],modal])):
                j = row['job']
                require(j['source']==st['job']['source'], 'different bank')
                spec = dict(bank(root/j['source']),tasks=1,ids=ids.tolist())
                require(sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==j['map_sha'],j['id'])
                if i:
                    require(j['first_step']==120 and j['new_images']==40*128, 'tail budget')
                    require(j['window_sha']==obs['job']['window_sha'], 'different state')
                    with np.load(row['path']) as f:
                        require(np.array_equal(hist[:40],f['route_history']), 'history mismatch')
    changes=np.stack(diffs)
    out=dict(slots=changes.size, changed_120_to_160=int(np.sum(maps)),
             changes={str(i):int((changes>=i).sum()) for i in [1,2,5]},
             mean_switches_by_level=changes.mean(axis=(0,2,3)).tolist())
    for mode in ('st','fixed','last','modal'):
        grid=original_grid if mode in ('st','fixed') else endings
        pair=[b+'_'+mode for b in BRANCHES]
        out[mode]=pair_summary(grid,*pair)
        out[mode]['mean_by_task']={t:pair_summary(grid,*pair,[k for k in KEYS if k[0]==t])['mean']
                                   for t in ('c10','c11')}
    return out


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),*sys.argv[2:]), indent=2))
