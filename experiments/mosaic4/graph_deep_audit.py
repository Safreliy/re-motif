"""Audit z90, reconstruct all generation-depth choices and export hard models.

Input files: raw source and task logs, unzipped checkpoint directory, plan.
Never read any official test label. Validation here means the held-out source pair.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import random
import zipfile

import codec
import export
import graph
import graph_deep as deep
import graph_fold
import graph_lineage
import library
import torch



def project(lib,g,seed):
    # Parse the emitted calls without inspecting address draws. A top-level
    # macro consumes gen+1 logical stages, then primitive fillers may follow.
    specs,out = deep.plan(seed)
    refs = list(range(48))
    index = 0
    cursor = 48
    for width,depth,src in specs:
        args = [refs[j] for j in src]
        left = depth
        while left:
            k,actual = g['nodes'][index]
            index += 1
            assert actual==args and graph.width(lib[k])==width
            left -= 1+lib[k]['gen']
            assert left>=0
            args = list(range(cursor,cursor+width))
            cursor += width
        refs.extend(args)
    assert index==len(g['nodes']) and g['out']==[refs[j] for j in out]
    short = random.Random(seed*37+742).randrange(8)==0
    if short:
        assert max(d for _,d,_ in specs)<=2
    return short,specs,out


def source(r,model,plan):
    b = plan['blocks'][r['block']]
    assert r['donors']==b['donors'] and r['recipients']==b['recipients']
    rounds,grow = r['rounds'],r['config']['grow']
    count,quota = 32//rounds,8//rounds
    assert r['config']==dict(mode='dag',grow=grow,steps=300,batch=64,population=count,
                             pack=8,rounds=rounds)
    assert r['plan_sha']==graph_fold.EXPECTED
    assert r['data_sha']=={name:{k:plan['tasks'][name]['sha256'][k] for k in ('fit','hold')}
                           for name in b['donors']}
    assert r['table_sha']==graph_fold.table_sha(model['w'])
    graph.validate(model['lib'],model['w'])
    lib,_ = library.base(r['seed'])
    maps = [deep.make_map(lib,r['seed']*1009+i,source=True) for i in range(8)]
    assert [p['step'] for p in r['log']]==([60,240] if rounds==2 else [60,120,180,240])
    for i,phase in enumerate(r['log']):
        assert phase['generation']==i+1 and len(phase['proposals'])==count
        assert len(phase['baseline'])==8
        top = sorted(range(8),key=lambda j:-phase['baseline'][j][j])[:4]
        proposals = phase['proposals']
        accepted = []
        seen = set()
        for p in sorted(proposals,key=lambda a:(-a['score'],a['index'])):
            assert p['scaffold_seed']==r['seed']*100000+700+i*count+p['index']
            assert len(p['acc'])==8
            score = sum(p['acc'])/8-1e-6*p['bits_proxy']-1e-5*p['mac_patch']
            assert abs(score-p['score'])<1e-12
            sig = json.dumps(p.get('type',p['index']),sort_keys=True)
            assert p['accepted']==(sig not in seen and len(accepted)<quota)
            seen.add(sig)
            if p['accepted']:
                accepted.append(p)
            if grow:
                d = p['source_task']
                assert d in top and p['donor']==b['donors'][d] and p['donor'] not in b['recipients']
                k = maps[d]['nodes'][p['source_pos']][0]
                assert k==p['type']['nodes'][0][0] and lib[k]['gen']==i and p['placements']>0
                temp = lib+[p['type']]
                g = deep.make_map(temp,p['scaffold_seed'],True,len(lib))
                bits,mac = graph_lineage.verify_cost(temp,g)
                assert bits+graph_lineage.verify_cost(lib,p['type'])[0]==p['bits_proxy']
                assert mac==p['mac_patch']
        assert len(accepted)==quota==phase['survivors']
        if grow:
            for a in accepted:
                assert a['id']==len(lib)
                lib.append(a['type'])
            maps = [deep.make_map(lib,accepted[j%quota]['scaffold_seed'],True,
                                  accepted[j%quota]['id']) for j in range(8)]
            for p,h in zip(accepted,phase['training_usage']):
                assert [sum(k==p['id'] for k,_ in g['nodes']) for g in maps]==h
    assert lib==model['lib']


def generations(lib):
    counts = []
    for t in lib:
        current = Counter([t['gen']])
        for k,_ in t.get('nodes',[]):
            current.update(counts[k])
        counts.append(current)
    return counts


def inspect_candidates(lib,key):
    """Check every emitted map against the common seed plan. Count all nested calls."""
    lookup = generations(lib)
    stats = []
    for i in range(32):
        seed = key*1009+i
        g = deep.make_map(lib,seed)
        short,specs,out = project(lib,g,seed)
        c = Counter()
        for k,_ in g['nodes']:
            c.update(lookup[k])
        stats.append(dict(short=short,hist=[c[j] for j in range(5)]))
    return stats


def audit(log,root,plan,manifest,dest):
    bank = {}
    pools = {}
    applied = set()
    masks = {}
    shared = {}
    models = {}
    records = []
    for r in sorted(graph_lineage.read(log),key=lambda r:r['method']!='deep_source'):
        model = graph_lineage.load_checkpoint(root,r)
        if r['method']=='deep_source':
            source(r,model,plan)
            assert r['checkpoint'] not in bank
            bank[r['checkpoint']] = (r,model)
            continue
        sr,state = bank[r['source']]
        t,s,rep,k = r['task'],r['seed'],r['support'],r['k']
        rounds,grow = sr['rounds'],sr['config']['grow']
        key = t,s,rep,k,rounds,grow
        assert key not in applied
        applied.add(key)
        assert r['mode']=='dag' and r['split']=='source_fold' and r['rounds']==rounds
        assert r['method']==('deep_grow' if grow else 'deep_static')
        assert r['source_sha']==sr['sha256'] and r['table_sha']==sr['table_sha']
        assert sr['block']==r['block'] and s==sr['seed'] and t in sr['recipients']
        assert sr['plan_sha']==r['plan_sha']
        p = plan['tasks'][t]['sha256']
        assert r['support_sha']==p['support'][str(k)][str(rep)] and r['query_sha']==p['query']
        assert r['adapt_seed']==s*100000+1000*rep+int(t[1:])
        assert state['lib']==model['lib'] and torch.equal(state['w'],model['w'])
        assert len(r['pred'])==r['n']==1200 and r['correct']==sum(y==j//240 for j,y in enumerate(r['pred']))
        pool_id = r['source'],t,rep
        if pool_id not in pools:
            pools[pool_id] = inspect_candidates(model['lib'],r['adapt_seed'])
        stats = pools[pool_id]
        short = sum((1<<i) for i,c in enumerate(stats) if c['short'])
        assert masks.setdefault((t,s,rep),short)==short
        a = r['log']
        winner = a['winner']
        assert len(a['correct'])==32 and winner==a['correct'].index(max(a['correct']))
        g = deep.make_map(model['lib'],r['adapt_seed']*1009+winner)
        assert model['map']==g and model['head'].shape==(193,5)
        verified = deep.check(model['lib'],g)
        assert all(a[j]==v for j,v in verified.items())
        usage = graph_lineage.visits(model['lib'],g)
        hist = [sum(n for (_,gen,_,_),n in usage.items() if gen==j) for j in range(5)]
        assert hist==stats[winner]['hist']
        none = sum(1<<i for i,c in enumerate(stats) if sum(c['hist'][2:])==0)
        if grow:
            assert none&short==short
        pair = export.encode(model,r['method'],manifest[t]['classes'])
        decoded = export.decode(*pair,numpy=False)
        assert decoded['lib']==model['lib'] and decoded['map']==model['map']
        assert torch.equal(decoded['w'],model['w']) and torch.equal(decoded['head'],model['head'])
        names = []
        for blob in pair:
            name = sha256(blob).hexdigest()
            assert models.setdefault(name,blob)==blob
            names.append(name)
        assert shared.setdefault(r['source'],names[0])==names[0]
        records.append(dict(checkpoint=r['checkpoint'],rounds=rounds,grow=grow,k=k,task=t,
                            seed=s,rep=rep,block=r['block'],winner=winner,short=short,no_late=none,
                            winner_hist=hist,ids=sorted({i for (i,j,_,_) in usage if j>0}),
                            shared=names[0],task_sha=names[1],bits=codec.cost(*pair),**verified))
    assert len(bank)==len(shared)==100 and len(records)==1200 and len(pools)==600 and len(masks)==150
    assert len({(s['block'],s['seed'],s['rounds'],s['config']['grow']) for s,_ in bank.values()})==100
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_STORED) as z:
        for name,buf in sorted(models.items()):
            z.writestr(zipfile.ZipInfo(name+'.nm4'),buf)
    return records


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[('G' if r['grow'] else 'S')+str(r['rounds'])+'/K'+str(r['k'])].append(r)
    table = {}
    for key,items in groups.items():
        n = len(items)
        assert n==150
        table[key] = dict(n=n,candidates=32*n,
            cost_bits_per_task={str(m):sum(r['bits'][f'n{m}'] for r in items)/(m*n) for m in (1,16,100)},
            short=sum(r['short'].bit_count() for r in items),
            no_short=sum(not r['short'] for r in items),
            no_gen2_candidates=sum(r['no_late'].bit_count() for r in items),
            no_gen2_winners=sum(not sum(r['winner_hist'][2:]) for r in items),
            searches_without_gen2_free=sum(not r['no_late'] for r in items),
            with_last=sum(bool(r['winner_hist'][r['rounds']]) for r in items),
            calls_per_gen=[sum(r['winner_hist'][i] for r in items) for i in range(5)],
            distinct_types=len({(r['block'],r['seed'],i) for r in items for i in r['ids']}),
            maxima={name:max(r[name] for r in items) for name in ('calls','depth','mac_patch')})
    return table


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--docs',type=Path,default=Path('docs/mosaic4'))
    p.add_argument('--out',type=Path,default=Path('docs/mosaic4'))
    args = p.parse_args()
    manifest = json.loads((args.docs/'manifest.json').read_text())['tasks']
    plan = graph_fold.read_plan(manifest,args.docs/'source_fold.json')
    rows = audit(args.log,args.root,plan,manifest,args.out/'graph_deep_models.zip')
    (args.out/'graph_deep_maps.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    (args.out/'graph_deep_summary.json').write_text(json.dumps(summary(rows),sort_keys=True,indent=2)+'\n')

