"""Recompute all three accuracies from class codes, with no torch imports."""
import argparse
import base64
from collections import defaultdict
import gzip
import hashlib
import json
import random
from pathlib import Path
from statistics import mean


def require(test, error):
    if not test:
        raise ValueError(error)


def read(path):
    data = Path(path).read_bytes()
    return gzip.decompress(data) if data[:2]==b'\x1f\x8b' else data


def load_lines(paths):
    for path in paths:
        for line in read(path).splitlines():
            yield json.loads(line)


def summary(rows):
    return dict(n=len(rows),sites=sum(r['sites'] for r in rows),
                active=sum(r['inherited_sites'] for r in rows),
                nonempty=sum(bool(r['inherited_sites']) for r in rows),
                fixed_pp=mean(r['original']-r['fixed'] for r in rows),
                refit_pp=mean(r['original']-r['refit'] for r in rows),
                changes_fixed=sum(r['changes_fixed'] for r in rows),
                changes_refit=sum(r['changes_refit'] for r in rows))


def verify_history(r,scores):
    """Reconstruct all prior births from the score ledger, including T1."""
    previous = []
    s = scores[r['name']]
    require(r['parent']==s['parent'],'parent name')
    for j in range(r['pos']-1,0,-1):
        p = scores[s['parent']]
        require(p['pos']==j and p['pt_sha']==s['parent_sha'],'broken parent hash')
        require(all(p[k]==s[k] for k in ('seed','inner','order','mode','k','recipe','phase')),
                'foreign history')
        previous.append(p)
        s = p
    births = [p['task'] for p in reversed(previous) if p.get('edit_kind')=='birth']
    by_type = dict(enumerate(births,48))
    roots = list(range(32,48))*((r['sites']+15)//16)
    random.Random(r['seed']).shuffle(roots)
    for link in r['links']:
        require(link['source']==roots[link['slot']],'source address')
        for address,task in link['lineage']:
            require(by_type.get(address)==task,'invalid birth task')
    prior = previous[0]
    if prior.get('edit_kind')=='birth':
        latest = sum(a['lineage'][0][0]==47+len(births) for a in r['links'])
        require(latest==prior['edit_sites'],'previous birth not fully called')


def verify(rows, scores, classes):
    require(rows,'empty diagnostic')
    groups = defaultdict(list)
    keys = set()
    for r in rows:
        name = r['name']
        s = scores[name]
        require(s['phase']=='test' and s['mode']=='cum' and s['method']=='growth'
                and s['k']==20 and 2<=s['pos']<=8, 'invalid scope')
        for k in ('task','order','seed','k','pos','inner','recipe','parent_sha','npz_sha'):
            require(r[k]==s[k],'metadata mismatch '+k)
        require(name not in keys,'duplicate row')
        keys.add(name)
        plan = name.split('/')[0]
        family = plan[:-2] if plan[-2:].isdigit() else plan
        groups[(family,r['recipe'],r['inner'])].append(r)
        links = r['links']
        slots = [a['slot'] for a in links]
        require(len(slots)==r['inherited_sites'] and sorted(set(slots))==slots and
                all(0<=t<r['sites'] for t in slots),'invalid call count')
        for a in links:
            ids = [t for t,task in a['lineage']]
            require(32<=a['source']<48 and len(ids)>0 and min(ids)>=48
                    and sorted(set(ids),reverse=True)==ids,'invalid ancestors')
        verify_history(r,scores)
        data = bytes.fromhex(r['predictions'])
        require(len(data)==1500 and max(data)<5,'invalid labels')
        if classes is not None:
            arr = base64.b64decode(classes[name],validate=True)
            require(hashlib.sha256(arr).hexdigest()==s['predictions'][r['task']],
                    'prediction digest')
            require(data[:500]==arr[:500],'probe mismatch')
        require(abs(s['accuracy'][0]-r['original'])<1e-8,'reference accuracy')
        for j,k in enumerate(('original','fixed','refit')):
            z = data[500*j:500*(j+1)]
            acc = sum(i//100==p for i,p in enumerate(z))/5
            require(abs(r[k]-acc)<1e-8,'accuracy '+k)
            if j:
                changes = sum(a!=b for a,b in zip(data,z))
                require(changes==r['changes_'+k] and (links or not changes),'changed predictions')
    result = []
    for (plan,recipe,inner),group in sorted(groups.items()):
        unique = {(r['seed'],r['order'],r['pos']) for r in group}
        seeds = sorted({s for s,o,p in unique})
        orders = sorted({o for s,o,p in unique})
        require(len(unique)==len(group)==len(seeds)*len(orders)*7,'incomplete chain')
        result.append(dict(plan=plan,recipe=recipe,inner=inner,seeds=seeds,orders=orders,
                           total=summary(group),positions=[
                               summary([r for r in group if r['pos']==p]) for p in range(2,9)]))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic',nargs='+')
    parser.add_argument('--scores',nargs='+',required=True)
    parser.add_argument('--classes',nargs='+')
    args = parser.parse_args()
    rows = [r for path in args.diagnostic for r in json.loads(read(path))]
    wanted = {r['name'] for r in rows}
    prior = {r['parent'] for r in rows}
    scores = {r['name']:r for r in load_lines(args.scores) if r['name'] in wanted|prior}
    classes = None
    if args.classes:
        classes = {name:v for name,v in load_lines(args.classes) if name in wanted}
    print(json.dumps(verify(rows,scores,classes),sort_keys=True,indent=2))
