"""Independent audit of inherited task routes and unique candidate programs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(obj):
    text = json.dumps(obj, sort_keys=True, separators=(',',':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def initial(seed, size):
    roots = list(range(32,48))*((size+15)//16)
    random.Random(seed).shuffle(roots)
    defs = [dict(kind='kernel',born='source') for _ in range(16)]
    defs += [dict(kind='P',left=i,right=(i+5)%16,born='source') for i in range(16)]
    defs += [dict(kind='Q',left=16+i,right=(3*i+1)%16,born='source') for i in range(16)]
    return defs,roots[:size]


def compiled(defs, routes):
    # Expand IDs independently to actual (A,B,C) calls. Equal address names
    # are immaterial here, only the kernels referenced by the nested graph count.
    require(all(0 <= q < len(defs) and defs[q]['kind']=='Q' for q in routes),'bad root')
    result = []
    for q in routes:
        spec = defs[q]
        p,c = spec['left'],spec['right']
        require(0 <= p < q and defs[p]['kind']=='P','bad nesting')
        a,b = defs[p]['left'],defs[p]['right']
        require(all(0 <= i < 16 and defs[i]['kind']=='kernel' for i in (a,b,c)),'bad leaf')
        result.append((a,b,c))
    return tuple(result)


def replay(row, defs, base):
    task = row['task']
    before = compiled(defs,base)
    keys = set()
    after, archive = base,defs
    proposals, choice = row['proposals'], row['choice']
    require(-1<=choice<len(proposals),'choice')
    if 'count' in row:
        require(len(proposals)==row['count'],'missing candidates')
    if 'ce' in row:
        losses = row['ce']
        require(len(losses)==len(proposals)+1 and all(map(math.isfinite,losses)),'bad scores')
        require(choice==min(range(len(losses)),key=losses.__getitem__)-1,'wrong minimum')
    for j,prop in enumerate(proposals):
        parent,new,target = prop['parent'],prop['definition'],prop['target']
        idx = [i for i,q in enumerate(base) if q==parent]
        placement = prop.get('placement','all')
        if placement=='late2':
            idx = idx[-2:]
        elif placement=='random2':
            idx = sorted(random.Random(row['proposal_seed']*29+j).sample(idx,min(2,len(idx))))
        else:
            require(placement=='all','placement')
        require(idx and idx==prop['positions'],'sites inconsistent with inherited map')
        candidate = defs
        if prop.get('rollback'):
            require(j+1==len(proposals) and new is None and parent==max(base)
                    and parent>=48,'rollback placement')
            ancestor=parent
            while ancestor>=48:
                ancestor=defs[ancestor]['parent']
            require(target==ancestor,'rollback target')
        if new is not None:
            require(target==len(defs) and new['born']==task and new['parent']==parent,'lineage')
            require(sum(new[k]==defs[parent][k] for k in ('left','right'))==1,'child edit')
            candidate = defs+[new]
            calls = compiled(candidate,[target])[0]
            require(calls not in compiled(defs,list(range(32,len(defs)))),'redundant birth')
        routes = base.copy()
        for site in idx:
            routes[site]=target
        key = compiled(candidate,routes)
        require(key!=before and key not in keys,'duplicate or empty edit')
        keys.add(key)
        if j==choice:
            after,archive = routes,candidate
    inherited = sum(t>=48 for t in base)
    info = dict(name=row['name'], proposals=len(proposals), unique=len(keys),
                birth=len(archive)>len(defs), inherited_sites=inherited, sites=len(base),
                retained_sites=sum(a==b and a>=48 for a,b in zip(base,after)),
                routes_sha=digest([archive,after]), candidates_sha=digest(sorted(keys)))
    if any(p.get('rollback') for p in proposals):
        info['rollback_sites']=len(proposals[-1]['positions']) if choice==len(proposals)-1 else 0
    return info,archive,after


def snapshot(root, name, sha):
    import torch
    path = root/(name+'.pt')
    require(hashlib.sha256(path.read_bytes()).hexdigest()==sha,'checkpoint sha')
    payload = torch.load(path,map_location='cpu',weights_only=True)
    return payload.get('model',payload)


def verify_pair(root, row):
    import torch
    prev = snapshot(root,row['parent'],row['parent_sha'])
    now = snapshot(root,row['name'],row['pt_sha'])
    t = row['task']
    tasks = list(prev['tasks'])
    require(list(now['tasks'])==tasks+[t],'task order')
    require(prev['config']==now['config'] and prev['seed']==now['seed'],'changed config or seed')
    for old in tasks:
        require(prev['tasks'][old]==now['tasks'][old],'changed old map')
        for suffix in ('weight','bias'):
            key = 'heads.'+old+'.'+suffix
            require(torch.equal(prev['state'][key],now['state'][key]),'changed old head')
    old_versions = prev.get('versions',{})
    versions = now.get('versions',{})
    allowed = set(old_versions)|{t}
    if tasks==['source']:
        allowed.add('source')
    require(set(old_versions) <= set(versions) <= allowed,'unexpected versions')
    for name,version in versions.items():
        mode = version['mode']
        require(mode in {'bank','bn','norm','filters'},'unknown stored mode')
        require(name in now['tasks'],'headless version')
        if name=='source' and name not in old_versions:
            require(mode=='bn','bad source preservation')
            expected={k:v for k,v in prev['state'].items() if k.endswith(
                ('running_mean','running_var'))}
        elif name!=t:
            require(old_versions[name]['mode']==mode,'version mode changed')
            expected = old_versions[name]['state']
        else:
            expected = {}
            for k,v in now['state'].items():
                layer = k.rsplit('.',1)[0]
                if layer=='patch.1' or (layer.startswith('mix.') and layer.endswith('.1')):
                    if mode!='filters' and (k.endswith(('running_mean','running_var')) or
                        (mode!='bn' and k.endswith(('weight','bias')))):
                        expected[k]=v
            if mode in ('bank','filters'):
                expected['bank']=now['state']['bank']
        stored=version['state']
        require(stored.keys()==expected.keys() and all(
            torch.equal(stored[k],expected[k]) for k in expected),'version mismatch')
    base = prev['tasks'][tasks[-1]]['map']
    if len(tasks)==1:
        require(initial(prev['seed'],len(base))==(prev['defs'],base),'unexpected source')
    info,defs,routes = replay(row,prev['defs'],base)
    require(now['defs']==defs and now['tasks'][t]['map']==routes,'checkpoint vs accepted edit')
    require(len(defs)<=now['config']['limit'],'archive overflow')
    require(len(tasks)<24,'task overflow')
    require((root/(row['name']+'.pt')).stat().st_size<=2**21,'state exceeds cap')
    info['bank_changed'] = not torch.equal(prev['state']['bank'],now['state']['bank'])
    return info


def summarize(rows):
    require(rows,'no matching rows')
    summary = dict(rows=len(rows),births=sum(x['birth'] for x in rows))
    for k in ('proposals','unique','inherited_sites','sites','retained_sites'):
        summary[k] = sum(x[k] for x in rows)
    return dict(summary=summary,rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('plans',nargs='+')
    args = parser.parse_args()
    rows = []
    for plan in args.plans:
        paths = sorted((args.root/plan).rglob('*.json'))
        require(paths,'empty plan '+plan)
        for path in paths:
            row = json.loads(path.read_text(encoding='utf8'))
            if not isinstance(row,dict) or not row.get('proposals'):
                continue
            try:
                rows.append(verify_pair(args.root,row))
            except Exception as exc:
                raise RuntimeError(str(path)) from exc
    print(json.dumps(summarize(rows),separators=(',',':')))


if __name__=='__main__':
    main()
