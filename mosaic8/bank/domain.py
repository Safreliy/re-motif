"""Exploratory B3×C/E and matched destination controls. No test reader."""
from collections import Counter
from copy import copy
import random
import time

import numpy as np
import torch

from .bench import assemble, base, datasets, dump, evaluate, load_map, parser
from .discrete import optimize, prepare
from .switch import encode_map,install,NAME,SEEDS


def control(mapping,learned,kind,seed):
    """Randomize donor ranks on exactly changed slots, or balance fan-out greedily."""
    r = np.asarray(mapping['routes'],dtype=np.int64).flatten()
    chosen = np.asarray(learned['routes']).flatten()
    rows = mapping['selected']
    lists = mapping['candidates']
    rng = random.Random(seed)
    if kind=='shuffle':
        changed = [j for j,i in enumerate(rows) if r[i]!=chosen[i]]
        ranks = [lists[j].index(chosen[rows[j]]) for j in changed]
        rng.shuffle(ranks)
        for j,k in zip(changed,ranks):
            r[rows[j]] = lists[j][k]
        assert all(r[i]!=lists[j][0] for j,i in enumerate(rows) if j in changed)
    elif kind=='balanced':
        counts = Counter()
        order = list(range(len(rows)))
        rng.shuffle(order)
        for j in order:
            d = min(lists[j],key=lambda a:(counts[a],lists[j].index(a)))
            counts[d] += 1
            r[rows[j]] = d
    elif kind=='uniform':
        for i,candidates in zip(rows,lists):
            r[i] = rng.choice(candidates)
    else:
        raise ValueError(kind)
    return r.reshape(np.shape(mapping['routes'])).tolist()


def diagnostics(mapping,routes):
    flat = np.asarray(routes).flatten()
    diff = flat!=np.asarray(mapping['routes']).flatten()
    mult = np.bincount(flat)
    n = len(routes[0])
    histogram = Counter(c.index(flat[i]) for i,c in zip(mapping['selected'],mapping['candidates']))
    return dict(changed=int(diff.sum()),fanout=int(mult.max()),squared=int(mult@mult),
                cross=int((flat//n!=np.arange(len(flat))//n).sum()),chooser=dict(histogram))


def main():
    p = parser()
    p.add_argument('--temp',type=float,default=.03)
    p.add_argument('--neg',type=int,default=32)
    p.add_argument('--per-domain',type=int,default=48)
    p.add_argument('--anchor',type=float,default=.5)
    p.add_argument('--sweeps',type=int,default=1)
    p.add_argument('--ce',type=float,nargs='+',default=[0.,.05])
    args = p.parse_args()
    if args.split!='dev':
        p.error('train/dev only')
    start = time.perf_counter()
    root = args.out
    dest = root/'domain'
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    teacher,tok = base(args)
    data = dict(datasets(args,tok))
    prepared = {}
    for seed in SEEDS:
        for domain in args.domains:
            sub = copy(args)
            sub.domains,sub.seed = [domain],seed
            prepared[domain,seed] = prepare(sub,teacher,tok,data)
    dump(dest/'fit.json',dict(config={k:str(v) for k,v in vars(args).items()},
                              ids={f'{d}_{s}':batch[-1] for (d,s),batch in prepared.items()}))
    model = assemble(teacher,root,root,NAME)
    fixed = load_map(root,NAME)
    ref = encode_map(fixed['routes'],fixed['routes'])
    results = {}

    def check(label,routes,training=None):
        payload = encode_map(routes,fixed['routes'])
        install(model,payload)
        path = dest/'maps'/f'{label}.u16'
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(payload)
        metrics = evaluate(model,data,dest/'ranks',label)
        results[label] = dict(metrics=metrics,train=training,elapsed=time.perf_counter()-start,
                              **diagnostics(fixed,routes))
        dump(dest/'results.json',results)

    check('fixed',fixed['routes'])
    for seed in SEEDS:
        mixed = load_map(root/f'discrete{seed}_0',NAME)
        check(f'mixed_{seed}',mixed['routes'])
        for kind in ('shuffle','balanced','uniform'):
            check(f'{kind}_{seed}',control(fixed,mixed,kind,seed))
        for ce in args.ce:
            for domain in args.domains:
                install(model,ref)
                sub = copy(args)
                sub.seed,sub.supervised = seed,ce
                name = f'{domain}_{ce:g}_{seed}'
                begin = time.perf_counter()
                routes,info = optimize(model,fixed,prepared[domain,seed],sub)
                info['seconds'] = time.perf_counter()-begin
                dump(dest/f'{name}.trace.json',info.pop('trace'))
                check(name,routes.tolist(),info)
    check('return',fixed['routes'])
    if results['return']['metrics']!=results['fixed']['metrics']:
        raise RuntimeError('incorrect return')
    print('seconds',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
