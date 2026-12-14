"""NumPy replay of hard maps, separate from model.forward and export code."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import tasks
from .graph import Graph


@lru_cache(None)
def dataset(phase, w):
    data = [tasks.data(phase, w, 0, 32, f) for f in tasks.PROGRAMS]
    pids = sum([tasks.program_ids(phase, f) for f in tasks.PROGRAMS], [])
    return pids, [np.concatenate(v).astype(np.float64) for v in zip(*data)]


@lru_cache(None)
def graph(name,w,d,address,seed):
    return Graph(name,w,d,'tile' if address=='patch' else address,seed)


def replay(c):
    g = graph(c['geometry'], c['W'], c['L'], c['address'], c['layout_seed'])
    programs, (x, y, q, target) = dataset(c['phase'], c['W'])
    assert programs == c['programs']
    states = [np.concatenate([x,q],axis=1)]
    if c['method']=='mlp':
        h = np.tanh(states[0] @ np.array(c['w1']))
        states.append(np.tanh(h @ np.array(c['w2'])))
    else:
        if c['method']=='independent':
            edges = np.array(c['weights'])
        else:
            ids = np.asarray(c['indices'])
            bank = np.asarray(c['bank'],dtype=np.float64)
            assert bank.shape == (len(programs) if c['method']=='joint' else 1,c['k'],g.D)
            slots = np.tile(g.slots, (len(x),1))
            n = g.S
            if c['address']=='patch':
                n += g.E//8
                route = ids[:,n:]
                assert route.min()>=0 and route.max()<8
                offsets = np.arange(g.E//8)
                slots[np.arange(len(x))[:,None],8*offsets + route] = g.P + offsets
            assert ids[:,:n].min()>=0 and ids[:,:n].max()<c['k']
            types = np.take_along_axis(ids,slots,axis=1)
            edges = bank[np.arange(len(x))[:,None] % len(bank),types,g.coefficients]
        for layer in g.layers:
            z = np.zeros((*states[-1].shape[:2], layer['width_out']))
            for src,dst,idx,_ in layer['edges']:
                z[:,:,dst] += states[-1][:,:,src]*edges[:,idx,None]
            if layer['skip']:
                z += states[-2]
            states.append(np.tanh(z * layer['scale']))

    def nmse(pred, truth):
        return np.sum((pred-truth)**2,axis=(1,2))/np.sum(truth**2,axis=(1,2))

    return nmse(states[-1][:,:32],y), nmse(states[-1][:,32:],target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('docs/mosaic2'))
    args = ap.parse_args()
    root = args.root
    groups = defaultdict(list)
    for path in sorted(root.glob('raw/*/metrics.jsonl')):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            groups[r['checkpoint']].append(r)
    assert groups
    initial = {}
    banks = {}
    errors = defaultdict(list)
    for name, rows in groups.items():
        c = json.loads((root/name).read_text())
        method = c['method']
        assert len(rows) == len(c['programs'])
        if method in ('transfer','matched'):
            source = json.loads((root/c['source']).read_text())
            assert c['bank']==source['bank']
        if c['phase']=='test' and method not in ('joint','independent','mlp'):
            key = tuple(c[k] for k in ('geometry','address','k','bank_seed'))
            start = key+(c['W'],c['L'])
            assert initial.setdefault(start,c['initial_indices'])==c['initial_indices']
            assert banks.setdefault(key+(method,),c['bank'])==c['bank']
        if method in ('rms','shuffle'):
            ref = np.array(json.loads((root/c['source']).read_text())['bank'])
            control = np.array(c['bank'])
            if method=='shuffle':
                np.testing.assert_array_equal(np.sort(ref,axis=1),np.sort(control,axis=1))
            else:
                np.testing.assert_allclose(np.linalg.norm(ref,axis=-1),
                                           np.linalg.norm(control,axis=-1),rtol=1e-6)
        assert c['odd_residual'] < 1e-5
        train, query = replay(c)
        for r in rows:
            i = r['task']
            assert all(c[k] == r[k] for k in ('method','geometry','address','k','bank_seed','W','L','phase','scale'))
            assert r['program_id']==c['programs'][i] and r['map_seed']==c['map_seeds'][i]
            err = max(abs(r['train_nmse']-train[i]), abs(r['nmse']-query[i]))
            assert err < 2e-5, (name,i,err)
            errors[method].append(float(err))
    result = {k:dict(cells=len(v),max_error=max(v)) for k,v in sorted(errors.items())}
    print(result)
    (root/'audit_replay.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
