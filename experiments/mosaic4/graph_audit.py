"""Reconstruct the selected hard search maps from raw logs, without any images."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import graph
import library


def details(lib,g):
    flat = graph.expand(lib,g)
    stages = graph.levels(lib,flat)
    depth = [0]*g['n']
    ancestors = [{i} for i in range(g['n'])]
    sources = Counter()
    shapes = Counter()
    skip = 0
    for k,src in flat['nodes']:
        size = graph.width(lib[k])
        shapes[f'{len(src)}->{size}'] += 1
        sources.update(set(src))
        d = 1+max(depth[j] for j in src)
        skip += sum(depth[j]+1<d for j in src)
        depth.extend([d]*size)
        ancestors.extend([set.union(*(ancestors[j] for j in src))]*size)
    reach = [ancestors[j] for j in flat['out']]
    assert set.union(*reach)==set(range(48))
    usage = defaultdict(list)

    def visit(t,ports):
        values = list(ports)
        for k,src in t['nodes']:
            args = [values[j] for j in src]
            if 'nodes' in lib[k]:
                usage[k].append(max(args)+1)
                values.extend(visit(lib[k],args))
            else:
                values.extend([max(args)+1]*graph.width(lib[k]))
        return [values[j] for j in t['out']]
    visit(g,[0]*48)
    metrics = dict(depth=max(stages),calls=len(flat['nodes']),
                   max_fanout=max(sources.values()),
                   shared_ports=sum(v>1 for v in sources.values()),
                   skipped_edges=skip,mac_patch=sum(len(s)*graph.width(lib[k]) for k,s in flat['nodes']),
                   reach_per_port=sum(map(len,reach))/48,
                   rgb_ports=sum(len({j//16 for j in a})==3 for a in reach),
                   macro_calls=sum(map(len,usage.values())),
                   macro_ids=len(usage),
                   repeated_macro_ids=sum(len(a)>1 for a in usage.values()),
                   multilevel_ids=sum(len(set(a))>1 for a in usage.values()))
    return metrics,shapes,usage


def audit(source,results,mode='free'):
    libs = {}
    for r in source:
        grow = r['config']['grow']
        lib,_ = library.base(r['seed'])
        if grow:
            for h in r['log']:
                for a in sorted((a for a in h['proposals'] if a['accepted']),key=lambda a:a['id']):
                    assert a['id']==len(lib)
                    lib.append(a['type'])
        graph.validate(lib)
        libs[r['seed'],grow] = lib
    stats = defaultdict(lambda:defaultdict(list))
    arities = defaultdict(Counter)
    usage = defaultdict(lambda:defaultdict(set))
    for r in results:
        method = r['method']
        if method not in ('free_static','free_grow') or r['k']!=100:
            continue
        lib = libs[r['seed'],method=='free_grow']
        seed = 100000*r['seed']+1000*r['support']+int(r['task'][1:])
        winner = r['log']['winner']
        assert winner==r['log']['correct'].index(max(r['log']['correct']))
        g = library.make_map(lib,seed*1009+winner,mode)
        metrics,counts,locations = details(lib,g)
        for k,v in metrics.items():
            stats[method][k].append(v)
        arities[method].update(counts)
        for k,levels in locations.items():
            use = usage[f"{r['seed']}/{k}"]
            use['tasks'].add(r['task'])
            use['levels'].update(levels)
    return dict(range_mean={m:{k:[min(v),round(sum(v)/len(v),4),max(v)] for k,v in s.items()}
                            for m,s in stats.items()},
                counts={m:len(s['depth']) for m,s in stats.items()},
                arities=arities,
                reuse={key:{k:sorted(v) for k,v in u.items()} for key,u in usage.items()})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('results',type=Path)
    p.add_argument('--mode',default='free')
    args = p.parse_args()
    print(json.dumps(audit(map(json.loads,args.source.read_text().splitlines()),
                           map(json.loads,args.results.read_text().splitlines()),args.mode),
                     indent=2,sort_keys=True))

