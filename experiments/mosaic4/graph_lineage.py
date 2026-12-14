"""Replay all birth decisions and count scalar-DAG invocations from hard maps.

No image labels, logits, or predictions needed. Counts are per spatial replica
before the 8x8 tiling. Supply --checkpoints to cross-check real map payloads.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import torch
import graph
import graph_modes
import library


def visits(lib,g):
    graph.expand(lib,g)
    calls = Counter()

    def run(t,depth,caller):
        local = list(depth)
        for k,src in t['nodes']:
            d = [local[j] for j in src]
            start = 1+max(d)
            calls[k,lib[k]['gen'],start,caller] += 1
            if 'nodes' in lib[k]:
                local.extend(run(lib[k],d,k))
            else:
                local.extend([start]*graph.width(lib[k]))
        return [local[j] for j in t['out']]

    run(g,[0]*g['n'],-1)
    return calls


def verify_cost(lib,g):
    bits = 8*(len(g['out'])+sum(len(src)+1 for _,src in g['nodes']))
    flat = graph.expand(lib,g)
    mac = sum(graph.width(lib[k])*len(src) for k,src in flat['nodes'])
    return bits,mac


def read(path):
    with open(path,encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def rebuild(r):
    seed,mode = r['seed'],r['config']['mode']
    lib,_ = library.base(seed)
    maps = [library.make_map(lib,seed*1009+i,mode) for i in range(10)]
    types = {}
    trained = []
    for h in r['log']:
        gen = h['generation']
        winners = []
        unique = set()
        for a in sorted(h['proposals'],key=lambda a:(-a['score'],a['index'])):
            t = a['type']
            donor = maps[a['source_task']]['nodes']
            pos = a['source_pos']
            j = a.get('child_pos',pos+1)
            assert donor[pos][0]==t['nodes'][0][0]
            assert donor[j][0]==t['nodes'][-1][0] or a['op']=='redirect'
            if 'observed_ports' in a:
                assert donor[j][1]==a['observed_ports']
            assert lib[donor[pos][0]]['gen']==gen-1
            # Replay all candidate substitutions, including the rejected ones.
            temp = lib+[t]
            graph.validate(temp)
            old = graph_modes.make_map(lib,a['scaffold_seed'],mode,source=True)
            g = graph_modes.make_map(temp,a['scaffold_seed'],mode,forced=len(lib),source=True)
            bits,mac = verify_cost(temp,g)
            assert verify_cost(lib,old)==(a['initial_bits'],a['initial_mac'])
            assert bits+verify_cost(lib,t)[0]==a['bits_proxy'] and mac==a['mac_patch']
            assert sum(k==len(lib) for k,_ in g['nodes'])==a['placements']>0
            sig = json.dumps(t,sort_keys=True)
            eligible = len(winners)<4 and sig not in unique
            assert a['accepted']==eligible
            unique.add(sig)
            if eligible:
                assert a['id']==len(lib)+len(winners)
                winners.append((a,g))
        assert len(unique)==h['distinct']
        assert len(winners)==h['survivors']
        maps = []
        new_id = len(lib)
        for i in range(10):
            a,g = winners[i%len(winners)]
            maps.append(dict(g,nodes=[[a['id'] if k==new_id else k,src] for k,src in g['nodes']]))
        for i,(a,_) in enumerate(winners):
            k = a['id']
            t = a['type']
            lib.append(t)
            types[k] = dict(seed=seed,id=k,gen=gen,op=a['op'],parents=[j for j,_ in t['nodes']],
                            delta_pp=round(a['delta']*100,6),
                            delta_penalized_pp=round(a['delta_penalized']*100,6),
                            source_task=f"c{a['source_task']:02}",source_pos=a['source_pos'],usage={})
            assert [sum(j==k for j,_ in g['nodes']) for g in maps]==h['training_usage'][i]
        trained.extend((gen,i,g) for i,g in enumerate(maps))
    return lib,types,trained


def load_checkpoint(root,r):
    path = root/r['checkpoint']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    return torch.load(path,map_location='cpu',weights_only=True)


def lineage(source,transfer,split,rows,root=None):
    lookup,bank = {},{}
    result = {}
    seen = set()
    frozen = {}
    verified = Counter()

    def record(family,seed,phase,task,k,rep,lib,g):
        for (idx,gen,level,caller),n in sorted(visits(lib,g).items()):
            rows.writerow([family,seed,phase,task,k,rep,idx,gen,level,caller,n])
            if gen:
                info = lookup[family,seed][idx]
                use = info['usage']
                stage = 'source' if phase.startswith('source') else 'k'+str(k)
                counts = use.setdefault(stage,{}).setdefault(task,{})
                counts[level] = counts.get(level,0)+n
                key = 'direct' if caller==-1 else 'nested'
                part = info.setdefault(key,{}).setdefault(stage,{}).setdefault(task,{})
                part[level] = part.get(level,0)+n

    for path in source:
        for r in read(path):
            if root:
                frozen[r['checkpoint']] = load_checkpoint(root,r)
            if not r['config']['grow']:
                continue
            family,seed = r['config']['mode'],r['seed']
            assert (family,seed) not in bank
            lib,types,training = rebuild(r)
            if root:
                assert frozen[r['checkpoint']]['lib']==lib
            bank[family,seed] = lib
            lookup[family,seed] = types
            result.setdefault(family,[]).extend(types.values())
            for phase,i,g in training:
                record(family,seed,'source'+str(phase),f'c{i:02}',0,-1,lib,g)
    for path in transfer:
        for r in read(path):
            if r.get('split')!=split or r['method'] not in ('free_grow','dag_grow','free_static','dag_static'):
                continue
            static = r['method'].endswith('_static')
            if static and not root:
                continue
            family,seed = r['mode'],r['seed']
            if (family,seed) not in bank:
                continue
            task,rep,k = r['task'],r['support'],r['k']
            key = family,seed,task,rep,k,static
            assert key not in seen,key
            seen.add(key)
            lib = frozen[r['source']]['lib'] if static else bank[family,seed]
            winner = r['log']['winner']
            score = r['log']['correct']
            assert winner==score.index(max(score))
            start = 100000*seed+1000*rep+(20 if task=='c10all' else int(task[1:]))
            g = library.make_map(lib,start*1009+winner,family)
            if root:
                obj = load_checkpoint(root,r)
                ref = frozen[r['source']]
                assert obj['map']==g and obj['lib']==lib==ref['lib']
                assert torch.equal(obj['w'],ref['w'])
                flat = graph.expand(lib,g)
                if family=='dag':
                    assert len(flat['nodes'])<=48 and len(graph.levels(lib,flat))<=12
                    assert verify_cost(lib,g)[1]<=1024
                verified[r['method'],k] += 1
            if static:
                continue
            record(family,seed,split,task,k,rep,lib,g)
    if not seen:
        raise ValueError('no matching hard maps')
    if root:
        print('Verified counts',sorted(verified.items()))
    for family,items in result.items():
        print(family,'maps',sum(k[0]==family and not k[-1] for k in seen),'types',len(items))
    return result


def summary(result):
    report = {}
    for family,types in result.items():
        phases = sorted({stage for a in types for stage in a['usage']})
        report[family] = {}
        for stage in phases:
            groups = {'all':lambda t:True}
            if stage!='source':
                groups['C100'] = lambda t:t!='c10all'
                groups['C10'] = lambda t:t=='c10all'
            report[family][stage] = {}
            for dataset,select in groups.items():
                counts = []
                direct = nested = 0
                for a in types:
                    tasks = [t for t in a['usage'].get(stage,{}) if select(t)]
                    counts.append(len(tasks))
                    direct += sum(sum(c.values()) for t,c in a.get('direct',{}).get(stage,{}).items()
                                  if select(t))
                    nested += sum(sum(c.values()) for t,c in a.get('nested',{}).get(stage,{}).items()
                                  if select(t))
                if direct+nested:
                    report[family][stage][dataset] = dict(
                        types=len(types),direct=direct,nested=nested,
                        task_histogram=dict(Counter(counts)),mean_tasks=sum(counts)/len(counts),
                        unused=counts.count(0),unused_fraction=counts.count(0)/len(counts))
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',required=True)
    p.add_argument('--transfer',nargs='+',required=True)
    p.add_argument('--split',choices=['validation','test'],required=True)
    p.add_argument('--checkpoints',type=Path)
    p.add_argument('--out',required=True)
    args = p.parse_args()
    buf = io.StringIO()
    rows = csv.writer(buf,lineterminator='\n')
    rows.writerow(['family','seed','phase','task','k','rep','id','gen','start','caller','calls'])
    data = lineage(args.source,args.transfer,args.split,rows,args.checkpoints)
    Path(args.out+'_summary.json').write_text(json.dumps(summary(data),indent=2,sort_keys=True)+'\n')
    Path(args.out+'.json').write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
    Path(args.out+'.csv.gz').write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))

