"""Exploratory damage tests on validation only. Never used for selection."""
import argparse
import copy
import json
from pathlib import Path

import torch
import data
import export
import graph
import library
import search


def mutate(lib,w,g,mode):
    lib = copy.deepcopy(lib)
    g = copy.deepcopy(g)
    if mode=='bypass':
        # All directly placed macros have exactly four inputs and outputs.
        # A literal identity table keeps their interface and node numbering.
        ident = torch.cat((torch.eye(4),torch.zeros(4,1)),dim=1)
        lib.append(dict(n=4,addr=list(range(len(w),len(w)+4)),act=['id']*4,gen=0))
        w = torch.cat((w,ident))
        for node in g['nodes']:
            if lib[node[0]]['gen']:
                node[0] = len(lib)-1
    elif mode.startswith('swap'):
        for gen in {'swap1':[1],'swap2':[2],'swap':[1,2]}[mode]:
            ids = [k for k,t in enumerate(lib) if t['gen']==gen]
            permutation = dict(zip(ids,ids[1:]+ids[:1]))
            for t in lib+[g]:
                for node in t.get('nodes',[]):
                    node[0] = permutation.get(node[0],node[0])
    elif mode!='base':
        raise ValueError(mode)
    graph.validate(lib,w)
    return lib,w,g


def eval_case(state,x,y,q,r):
    out = {}
    for mode in ['base','swap1','swap2','swap','bypass']:
        lib,w,g = mutate(state['lib'],state['w'],state['map'],mode)
        f = search.features(lib,w,[g],torch.cat((x,q)),batch=128)[0]
        scores = []
        for h in [state['head'],search.ridge(f[:len(x)],y,5)]:
            pred = graph.predict(f[len(x):],h).argmax(1)
            scores.append(int((pred==r).sum()))
        out[mode] = scores
    return out


@torch.no_grad()
def run(args):
    manifest = json.loads(args.manifest.read_text())
    train = data.read(args.cifar,'c100')[0]['train']
    rows = []
    for family,series in [('spatial','f02'),('dag','h02')]:
        folder = args.models/series
        raw = [json.loads(s) for s in (args.logs/(series+'.jsonl')).read_text().splitlines()]
        for line in (folder/'replay.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['method']!='free_grow':
                continue
            task = r['task']
            assert task in ('c10','c11') and r['k']==100
            t = manifest['tasks'][task]
            state = export.load(folder/'models'/r['paths']['task'],numpy=False)
            info, = [u for u in raw if all(u[j]==r[j] for j in ('method','seed','support','task','k'))]
            assert info['split']=='validation' and info['mode']==family
            start = data.adapt_seed(task,r['seed'],r['support'])
            g = library.make_map(state['lib'],start*1009+info['log']['winner'],family)
            assert g==state['map']

            def batch(groups):
                ix = [idx for group in groups for idx in group]
                y = torch.tensor([i for i,group in enumerate(groups) for _ in group])
                return (torch.from_numpy(train[ix]).float()-127.5)/127.5,y

            x,y = batch([v[:100] for v in t['support'][str(r['support'])]])
            q,labels = batch(t['hold'])
            hits = eval_case(state,x,y,q,labels)
            rows.append(dict(family=family,task=task,seed=r['seed'],support=r['support'],
                             correct=hits,gpu=r['correct'],n=len(q),task_sha=r['task_sha']))
        print(family,len(rows),flush=True)
    assert len(rows)==60
    return rows


def bypass_reach(state):
    # Structural reachability through nonzero weights *before* ReLU gating.
    # Macro ports become wires, so an unused output can now disconnect pixels.
    lib,w,g = state['lib'],state['w'].tolist(),state['map']
    signals = [{i} for i in range(48)]
    for k,src in g['nodes']:
        args = [signals[j] for j in src]
        if lib[k]['gen']:
            signals.extend(args)
        else:
            for row in lib[k]['addr']:
                signals.append(set().union(*(a for i,a in enumerate(args) if w[row][i]!=0)))
    ports = [signals[j] for j in g['out']]
    live = set.union(*ports)
    return dict(rgb=[sum(i//16==c for i in live) for c in range(3)],
                live=len(live),passthrough=sum(len(s)==1 for s in ports),
                mixed=sum(len({i//16 for i in s})==3 for s in ports))


def add_coverage(models,rows):
    index = {(r['family'],r['task'],r['seed'],r['support']):r for r in rows}
    for family,series in [('spatial','f02'),('dag','h02')]:
        folder = models/series
        for line in (folder/'replay.jsonl').read_text().splitlines():
            r = json.loads(line)
            if r['method']=='free_grow':
                obj = export.load(folder/'models'/r['paths']['task'],numpy=False)
                row = index[family,r['task'],r['seed'],r['support']]
                assert row['task_sha']==r['task_sha']
                row['bypass_reach'] = bypass_reach(obj)


def per_task(rows):
    def spread(v):
        return [min(v),round(sum(v)/len(v),5),max(v)]

    table = {}
    for task in sorted(set(r['task'] for r in rows)):
        part = [r for r in rows if r['task']==task]
        delta = {}
        for mode in ('swap','bypass'):
            delta[mode] = [round(sum(100*(r['correct'][mode][i]-r['correct']['base'][i])/r['n']
                                    for r in part)/len(part),5) for i in range(2)]
        reach = [r['bypass_reach'] for r in part]
        table[task] = dict(n=len(part),delta_pp=delta,
                           live=spread([d['live'] for d in reach]),
                           rgb=[spread([d['rgb'][i] for d in reach]) for i in range(3)],
                           single=spread([d['passthrough'] for d in reach]),
                           mixed=spread([d['mixed'] for d in reach]))
    return table


def summarize(rows):
    from stats import describe
    result = {}
    for family in ('spatial','dag'):
        data = [r for r in rows if r['family']==family]
        result[family] = dict(
            gpu_mismatched_counts=sum(r['correct']['base'][0]!=r['gpu'] for r in data),
            n=len(data),
            mean_percent={mode:[round(sum(100*r['correct'][mode][i]/r['n'] for r in data)/len(data),5)
                                for i in range(2)] for mode in data[0]['correct']})
        result[family]['by_task'] = per_task(data)
        effects = {}
        for mode in data[0]['correct']:
            if mode=='base':
                continue
            effects[mode] = []
            for i in range(2):
                points = {(r['task'],r['seed'],r['support']):
                          100*(r['correct'][mode][i]-r['correct']['base'][i])/r['n']
                          for r in data}
                interval = describe(points)
                effects[mode].append([round(interval[k],5) for k in ('mean','lo','hi')])
        result[family]['delta_pp_mean_lo_hi'] = effects
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('cifar',type=Path)
    p.add_argument('logs',type=Path)
    p.add_argument('models',type=Path)
    p.add_argument('out',type=Path)
    torch.set_num_threads(1)
    args = p.parse_args()
    data_rows = run(args)
    add_coverage(args.models,data_rows)
    table = summarize(data_rows)
    print(table)
    args.out.write_text(json.dumps(dict(columns=['fixed','refit'],summary=table,rows=data_rows),
                                   sort_keys=True,indent=2)+'\n')

