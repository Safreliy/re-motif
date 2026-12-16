"""Recompute deltas from raw dev interventions without importing training code."""
import json
import math

if __package__:
    from .audit import documents, require, SEEDS
else:
    from audit import documents, require, SEEDS


def probe_rows(root, runs):
    def read(name, filename):
        path = root/'runs'/name/(filename+'.json')
        if not path.is_file():
            return None
        probe = json.loads(path.read_bytes())
        run = runs[name]
        require(probe['data_sha256']==run['rows'][0]['data_sha256'] and
                probe.get('step',probe.get('steps'))==4096, 'wrong probe source')
        if 'graph' in probe:
            require(probe['graph']['routes']==run['rows'][-1]['routes'],'probe route mismatch')
        reload = path.parent/'reload.json'
        if reload.exists() and 'checkpoint_sha256' in probe:
            require(json.loads(reload.read_bytes())['sha256']==probe['checkpoint_sha256'],
                    'probe checkpoint mismatch')
        return probe

    def delta(row,base):
        a,b = documents(row),documents(base)
        require(set(a)==set(b)==set(range(8)) and all(a[i][0]==b[i][0] for i in a)
                and row['n_tokens']==39687, 'wrong probe documents')
        return math.fsum(a[i][1]-b[i][1] for i in a)/row['n_tokens']

    blocks, specialization, hierarchy = [], [], []
    for name in ('shared_17','evo_17','evo_random_17','nearby_17'):
        raw = read(name,'diagnose')
        if not raw:
            continue
        trace = raw['trace']
        counts = [sum(trace,[]).count(i) for i in range(8)]
        require(trace==raw['graph']['routes'] and counts==raw['counts'] and sum(counts)==24
                and raw['tokens']==2048 and raw['dev_docs']==list(range(8))
                and raw['config']==runs[name]['config'] and not raw['bf16'], 'bad trace')
        total = sum(counts)
        effective = math.exp(-math.fsum(c/total*math.log(c/total) for c in counts if c))
        require(math.isclose(effective,raw['effective_blocks'],rel_tol=1e-6), 'effective blocks')
        changes = {}
        for row in raw['interventions']:
            key = row['kind'],row['index']
            value = (row['nll_sum']-raw['nll_sum'])/raw['tokens']
            require(key not in changes and math.isclose(value,row['delta_nll_per_token'],abs_tol=1e-10)
                    and math.isclose(math.exp(value),row['ppl_ratio']), 'bad block intervention')
            changes[key] = value
        require(len(changes)==17 and abs(changes['restored',None])<1e-5, 'restoration failed')
        drops = [changes['disable_block',i] for i in range(8)]
        blocks.append([name,f'{effective:.2f}',sum(x>0 for x in drops),
                       f'{min(drops):.5f}',f'{max(drops):.5f}',
                       f"{changes['rotate_layers',None]:.5f}",f"{changes['rotate_ids',None]:.5f}"])
    for family in ('evo','evo_random'):
        for seed in SEEDS:
            name = f'{family}_{seed}'
            raw = read(name,'specialization')
            if not raw:
                continue
            require(raw['history']['seed']==seed and raw['history']['random']==(family=='evo_random')
                    and raw['split']=='dev' and not raw['bf16'], 'specialization identity')
            swaps, ties = [], []
            for pair in raw['surviving_pairs']:
                swaps.append(delta(pair['swap'],raw['baseline']))
                best = min(delta(pair[k],raw['baseline']) for k in ('parent_only','clone_only'))
                require(math.isclose(best,pair['best_retie_delta_nll'],abs_tol=1e-10),'best tie mismatch')
                ties.append(best)
            if ties:
                specialization.append([name,len(ties),sum(v>0 for v in swaps),sum(v>0 for v in ties),
                                       f'{min(swaps):.5f}',f'{min(ties):.5f}'])
    for name in ('hier_17','flat_17'):
        raw = read(name,'probe_hierarchy')
        if not raw:
            continue
        require(raw['split']=='dev' and raw['seed']==17 and raw['amp'], 'hierarchy identity')
        rows = raw['rows']
        changes = {}
        for row in rows:
            key = row['op'],tuple(row['layers'])
            change = delta(row,rows[0])
            require(key not in changes and math.isclose(change,row['delta_nats'],abs_tol=1e-10),
                    'bad hierarchy intervention')
            changes[key] = change
        require(len(changes)==10 and rows[0]['op']=='base','hierarchy probe coverage')
        for pair in ((0,2),(1,3)):
            singles = sum(changes['drop',(i,)] for i in pair)
            both = changes['drop_group',pair]
            hierarchy.append([name,' + '.join(map(str,pair)),f'{singles:.5f}',f'{both:.5f}',
                              f'{both-singles:+.5f}',f"{changes['swap_second',(0,3,2,1)]:.5f}"])
    return blocks,specialization,hierarchy


def match_gradients(reference, nearby):
    """Identify a call by the full FFN row and port, independently of its depth."""
    from itertools import combinations
    from statistics import median
    require(reference['trace']==[nearby['trace'][j] for j in (0,3,1,4,2,5)],
            'unexpected nearby permutation')
    require(all(reference[k]==nearby[k] for k in ('data_sha256','dev_docs','tokens','step','bf16')),
            'different gradient batches')

    def pairs(probe):
        routes = probe['trace']
        result = {}
        for row in probe['conflict']:
            block = row['block']
            slots = [(i,j) for i,layer in enumerate(routes) for j,b in enumerate(layer) if b==block]
            require(len(slots)==3 and slots==list(map(tuple,row['slots'])),'wrong gradient addresses')
            for (u,v),cos in zip(combinations(slots,2),row['pair_cos'],strict=True):
                key = (block,tuple(sorted((tuple(routes[i]),j) for i,j in (u,v))))
                require(key not in result and -1.000001<=cos<=1.000001,'invalid pair gradient')
                result[key] = (abs(u[0]-v[0]),cos)
        return result

    a,b = pairs(reference),pairs(nearby)
    require(len(a)==24 and a.keys()==b.keys(),'gradient matching failed')
    changes = {key:[] for key in ('closer','same','farther')}
    for key,(old_distance,old_cos) in a.items():
        new_distance,new_cos = b[key]
        group = 'closer' if new_distance<old_distance else 'same' if new_distance==old_distance else 'farther'
        changes[group].append(new_cos-old_cos)
    return [median(x[1] for x in model.values()) for model in (a,b)],changes


def learned_changes(run):
    graph = run['rows'][-1]['graph']
    steps = run['config']['steps']
    require(graph['kind']=='learned' and len(graph['visits'])==len(graph['scores'])==
            len(graph['routes'])==len(graph['replacements'])==6, 'learned layer count')
    for i,visits in enumerate(graph['visits']):
        scores = graph['scores'][i]
        require(len(visits)==len(scores)==8 and all(type(n)==int and 0<=n<=steps for n in visits)
                and sum(visits)==4*steps and all(math.isfinite(x) for x in scores),
                'learned visits')
        selected = graph['routes'][i]
        require(len(set(selected))==4 and set(selected)<=set(range(8)) and
                min(scores[k] for k in selected)>=max(v for k,v in enumerate(scores) if k not in selected),
                'learned top four')
        require(0<=graph['replacements'][i]<=4*steps, 'invalid learned replacement count')
    return sum(graph['replacements'])


def batch_gradients(root,runs):
    """Recompute matched-gradient statistics from the seven raw batches."""
    from statistics import median
    path = root/'runs/nearby_17/gradient_batches.json'
    if not path.exists():
        return []
    export = json.loads(path.read_bytes())
    raw = export['raw']
    require(raw['seed']==17 and raw['step']==4096 and len(raw['batches'])==7,
            'incorrect gradient replication')
    refs = {}
    for i,kind in enumerate(('shared','nearby')):
        name = kind+'_17'
        ref = json.loads((root/'runs'/name/'diagnose.json').read_bytes())
        require(raw['checkpoints'][kind]==ref['checkpoint_sha256']
                and raw['data_sha256']==ref['data_sha256']==runs[name]['rows'][0]['data_sha256']
                and raw['routes'][i]==ref['trace'], 'gradient model mismatch')
        refs[kind] = ref
    counts = {d['id']:d['n_tokens'] for d in runs['shared_17']['curve'][-1]['docs']}
    result = []
    for i,batch in enumerate(raw['batches']):
        ids = list(range(8*i,8*i+8))
        require(batch['docs']==ids and batch['tokens']==sum(min(counts[j],256) for j in ids),
                'misaligned gradient documents')
        probes = []
        for kind,ref in refs.items():
            item = batch[kind]
            require(0<=item['error']<1e-5 and math.isfinite(item['nll_sum']) and item['nll_sum']>0,
                    'invalid gradient measurement')
            conflicts = [dict(c,pair_cos=item['cos'][c['block']]) for c in ref['conflict']]
            require(len(item['cos'])==8,'wrong gradient bank')
            probes.append(dict(ref,dev_docs=ids,tokens=batch['tokens'],conflict=conflicts))
        med,groups = match_gradients(*probes)
        if i==0:
            original = groups
        saved = export['summary']['batches'][i]
        delta = med[1]-med[0]
        require(math.isclose(delta,saved['median_difference'],abs_tol=1e-10),
                'gradient median mismatch')
        row = dict(ids=ids,tokens=batch['tokens'],delta=delta,med=med)
        for group,values in groups.items():
            def sign(x):
                return (x>0)-(x<0)
            same = sum(sign(a)==sign(b) for a,b in zip(values,original[group],strict=True))
            s = saved['unchanged' if group=='same' else group]
            require(same==s['same_sign'] and s['n']==len(values) and
                    math.isclose(median(values),s['median_change'],abs_tol=1e-10),
                    'gradient agreement mismatch')
            row[group] = (same,len(values))
        result.append(row)
    return result
