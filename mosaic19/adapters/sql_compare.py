"""Independent paired review of SQL results, resampling databases, not questions."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random


def compare(manifest,teacher,candidate):
    tasks = manifest['tasks']
    ids = {d['id'] for d in tasks}
    if len(ids)!=len(tasks) or Counter(d['gold'] for d in tasks)!=Counter({i:len(ids)//4 for i in range(4)}):
        raise ValueError('unbalanced manifest or duplicate ids')
    def check(result):
        rows = {r['id']:r for r in result['rows']}
        if set(rows)!=ids or len(result['rows'])!=len(ids):
            raise ValueError('task count mismatch')
        for d in tasks:
            r = rows[d['id']]
            if any(r[k]!=d[k] for k in ('gold','token_sha256','db_sha256','prompt_sha256')):
                raise ValueError('task mismatch')
            if r['pred'] not in range(4) or r['correct']!=int(r['pred']==d['gold']):
                raise ValueError('invalid answer')
        if sum(r['correct'] for r in rows.values())!=result['correct']:
            raise ValueError('count mismatch')
        return rows
    a,b = check(teacher),check(candidate)
    groups = defaultdict(list)
    for d in tasks:
        i = d['id']
        groups[d['db_sha256']].append((b[i]['correct']-a[i]['correct'],b[i]['nll']-a[i]['nll']))
    blocks = [(len(g),sum(v for v,_ in g),sum(w for _,w in g)) for g in groups.values()]
    def delta(sample):
        n,v,w = map(sum,zip(*sample))
        return 100*v/n,w/n
    rng = random.Random(1919)
    boot = [delta(rng.choices(blocks,k=len(blocks))) for _ in range(10000)]
    def ci(k):
        values = sorted(v[k] for v in boot)
        return [values[249],values[9749]]
    return dict(n=len(ids),dbs=len(groups),teacher=audit_fraction(a),candidate=audit_fraction(b),
                flips=sum(a[i]['pred']!=b[i]['pred'] for i in ids),
                delta_pp=delta(blocks)[0],delta_pp_ci=ci(0),delta_nll=delta(blocks)[1],delta_nll_ci=ci(1))


def audit_fraction(rows):
    return sum(r['correct'] for r in rows.values())/len(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('network',type=Path)
    parser.add_argument('--packed',nargs='*',type=Path,default=[])
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    runs = json.loads(args.network.read_bytes())['sql']
    for path in args.packed:
        records = [json.loads(s) for s in path.read_text('utf-8-sig').splitlines()]
        starts = [r for r in records if r['event']=='start']
        scores = [r for r in records if r['event']=='sql']
        if len(starts)!=1 or len(scores)!=1 or starts[0]['args']['depth']!=40:
            raise ValueError(f'expected one SQL run with all 40 layers in {path}')
        if scores[0]['pid']!=starts[0]['pid'] or path.stem in runs:
            raise ValueError(f'run identity mismatch in {path}')
        runs[path.stem] = scores[0]
    print(json.dumps({k:compare(manifest,runs['teacher'],v) for k,v in runs.items()},indent=2))
