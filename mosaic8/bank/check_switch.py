"""Independent verifier for the B3 payloads, clean ranks and paired domain controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .paired import METRICS,rank_file
from .switch import NAME,SEEDS,read_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(root,split):
    folder = root/'switch'
    selection = folder/'selection.json'
    meta = read_json(selection)
    if meta['name']!=NAME or meta['seeds']!=list(SEEDS) or meta['supervised']!=0:
        raise ValueError('unexpected experimental selection')
    if sha(root/'order.npy')!=meta['order_sha256']:
        raise ValueError('wrong bank permutation')
    replay = read_json(folder/split/'replay.json')
    if sha(selection)!=replay['selection']:
        raise ValueError('selection changed')
    fixed = np.asarray(read_json(root/'maps'/f'{NAME}.json')['routes'])
    used = np.unique(fixed)
    if len(used)!=meta['storage']['unique']:
        raise ValueError('incorrect physical count')
    out = {}
    for label in ['fixed',*map(str,SEEDS)]:
        base = root if label=='fixed' else root/f'discrete{label}_0'
        spec = base/'maps'/f'{NAME}.json'
        record = meta['maps'][label]
        raw = folder/'maps'/record['file']
        if sha(spec)!=record['source'] or sha(raw)!=record['sha256'] or raw.stat().st_size!=3072:
            raise ValueError(f'mismatch: {label}')
        slots = np.frombuffer(raw.read_bytes(),dtype='<u2')
        if not np.array_equal(np.unique(slots),np.arange(len(used))):
            raise ValueError('unexpected live slots')
        global_ids = used[slots]
        mapping = read_json(spec)
        if not np.array_equal(global_ids,np.asarray(mapping['routes']).ravel()):
            raise ValueError('map does not expand to recorded addresses')
        cross = np.flatnonzero(global_ids//64!=np.arange(len(slots))//64)
        multiplicity = np.bincount(slots)
        out[label] = dict(changed=int((global_ids!=fixed.ravel()).sum()),
                          max_uses=int(multiplicity.max()),
                          singleton=int((multiplicity==1).sum()),
                          cross_calls=[[int(a),int(global_ids[a])] for a in cross])
        for domain in meta['domains']:
            digest = sha(folder/split/f'{label}.{domain}.jsonl')
            if digest!=replay['metrics'][label][domain]['rank_sha256']:
                raise ValueError('rank file changed')
            if split=='dev' and digest!=record['dev'][domain]['rank_sha256']:
                raise ValueError('different from original dev run')
            if label=='fixed' and digest!=sha(folder/split/f'return.{domain}.jsonl'):
                raise ValueError('switch back failed')
    return dict(selection=sha(selection),bank=meta['bank_sha256'],payloads=out)


def contrast(path,domain,treatment,control,draws=10000,language=None):
    """Paired comparison. Each template may include a {seed} for independent fit runs."""
    def load(pattern):
        return [rank_file(path/f'{pattern.format(seed=s)}.{domain}.jsonl') for s in SEEDS]
    a,b = load(treatment),load(control)
    ref = a[0]
    ids = sorted(i for i in ref if language is None or ref[i]["lang"]==language)
    group = 'family' if domain=='pg' else 'id'
    clusters = [ref[i][group] for i in ids]
    if any(r.keys()!=ref.keys() or [r[i][group] for i in ids]!=clusters for r in a+b):
        raise ValueError('inconsistent paired samples')
    _,ix = np.unique(clusters,return_inverse=True)
    n = int(ix.max()+1)
    indices = np.random.default_rng(808).integers(n,size=(draws,n))
    counts = np.bincount(ix)[indices].sum(1)
    result = dict(n_queries=len(ids),n_units=n,draws=draws)
    for key in METRICS:
        def extract(rows):
            return np.array([[r[i][key] for i in ids] for r in rows])
        x,y = extract(a),extract(b)
        delta = (x-y).mean(0)
        replicates = np.bincount(ix,weights=delta)[indices].sum(1)/counts
        result[key] = dict(treatment=x.mean(),control=y.mean(),
                           sd=x.mean(1).std(ddof=1),means=x.mean(1).tolist(),
                           delta=delta.mean(),delta_sd=(x-y).mean(1).std(ddof=1),
                           ci=np.quantile(replicates,[.025,.975]).tolist(),
                           wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    return result



def english_interaction(path,ce,draws=10000,pg_challenge=None):
    """Exploratory domain study only; resample PG EN families then FiQA qids independently."""
    report = {}
    for key in METRICS:
        rng = np.random.default_rng(808)
        sampled = np.zeros(draws)
        means = np.zeros(len(SEEDS))
        changed = {}
        for own,foreign in [('pg','fiqa'),('fiqa','pg')]:
            def rows(model,seed):
                if pg_challenge is not None and own=='pg':
                    if ce!='0':
                        raise ValueError('challenge has only the no-CE branch')
                    role = 'own' if model=='pg' else 'foreign'
                    rows = rank_file(pg_challenge/f'{role}_{seed}.pg.jsonl')
                else:
                    rows = rank_file(path/f'{model}_{ce}_{seed}.{own}.jsonl')
                return {i:r for i,r in rows.items() if r['lang']=='en'}
            pairs = [(rows(own,s),rows(foreign,s)) for s in SEEDS]
            ref = pairs[0][0]
            if not all(a.keys()==b.keys()==ref.keys() for a,b in pairs):
                raise ValueError('different EN queries')
            ids = sorted(ref)
            groups = [ref[i]['family'] if own=='pg' else i for i in ids]
            _,ix = np.unique(groups,return_inverse=True)
            diffs = np.asarray([[a[i][key]-b[i][key] for i in ids] for a,b in pairs])
            n = int(ix.max()+1)
            indices = rng.integers(n,size=(draws,n))
            counts = np.bincount(ix)[indices].sum(1)
            sampled += np.bincount(ix,weights=diffs.mean(0))[indices].sum(1)/counts
            means += diffs.mean(1)
            effect = np.abs(diffs.mean(0))>1e-12
            changed[own] = dict(n=len(ids),nonzero=int(effect.sum()),
                                affected_clusters=len(np.unique(ix[effect])))
        report[key] = dict(delta=means.mean(),ci=np.quantile(sampled,[.025,.975]).tolist(),
                           means=means.tolist(),sd=means.std(ddof=1),changes=changed)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--controls',action='store_true')
    p.add_argument('--shuffle',action='store_true')
    a = p.parse_args()
    if a.controls:
        if a.split!='dev':
            p.error('exploratory controls are dev only')
        out = {}
        for domain,other in [('pg','fiqa'),('fiqa','pg')]:
            pairs = [('mixed_{seed}',k+'_{seed}') for k in ('shuffle','balanced','uniform')]
            for ce in ['0','0.05']:
                mine,foreign = domain+'_'+ce+'_{seed}',other+'_'+ce+'_{seed}'
                pairs += [(mine,control) for control in (foreign,'mixed_{seed}','fixed')]
            out[domain] = {x+' vs '+y:contrast(a.root/'domain'/'ranks',domain,x,y) for x,y in pairs}
            if domain=='pg':
                for lang in ('ru','en'):
                    out['pg_'+lang] = {x+' vs '+y:contrast(a.root/'domain'/'ranks',domain,x,y,language=lang)
                                       for x,y in pairs if x.startswith('pg_')}
        out['interaction'] = {ce:english_interaction(a.root/'domain'/'ranks',ce) for ce in ['0','0.05']}
    else:
        out = inspect(a.root,a.split)
        for domain in ('pg','fiqa'):
            out[domain] = {c:contrast(a.root/'switch'/a.split,domain,'{seed}',c) for c in ['fixed','base']}
        if a.shuffle:
            path = a.root/'switch'/a.split
            report = read_json(path/'shuffle.json')
            for domain in ('pg','fiqa'):
                for seed in SEEDS:
                    label = f'shuffle_{seed}'
                    item = report[label]
                    if (sha(a.root/'domain'/'maps'/f'{label}.u16')!=item['sha256']
                            or sha(path/f'{label}.{domain}.jsonl')!=item['metrics'][domain]['rank_sha256']):
                        raise ValueError('different permutation or ranking file')
                out[domain]['shuffle'] = contrast(path,domain,'{seed}','shuffle_{seed}')
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
