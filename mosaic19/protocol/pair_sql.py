"""Pair SQL MCQ selections by original task. Resample whole databases."""
import argparse
import json
import math
import random
from pathlib import Path


def paired_sql(manifest,teacher,student,repeats=5000):
    tasks = manifest['tasks']
    def indexed(rows):
        by_id = {r['id']:r for r in rows}
        if len(by_id)!=len(rows) or set(by_id)!={t['id'] for t in tasks}:
            raise ValueError('missing, repeated or extra task')
        return by_id
    indexed(tasks)
    t,s = indexed(teacher['rows']),indexed(student['rows'])
    groups = {}
    for task in tasks:
        i = task['id']
        for row in (t[i],s[i]):
            if any(task[k]!=row[k] for k in ('db_sha256','gold','prompt_sha256','token_sha256')):
                raise ValueError('unpaired inputs')
            if row['pred'] not in range(4) or row['correct']!=int(row['pred']==task['gold']):
                raise ValueError('invalid selection')
            if not math.isfinite(row['nll']) or row['nll']<0:
                raise ValueError('invalid NLL')
        groups.setdefault(task['db_sha256'],[]).append(i)
    def score(ids):
        n = len(ids)
        return (100*sum(t[i]['correct']-s[i]['correct'] for i in ids)/n,
                math.fsum(s[i]['nll']-t[i]['nll'] for i in ids)/n)
    for data,by_id in [(teacher,t),(student,s)]:
        if not math.isclose(sum(r['correct'] for r in by_id.values())/len(tasks),data['accuracy']):
            raise ValueError('inconsistent accuracy')
    rng = random.Random(1919)
    clusters = sorted(groups)
    point = score(sorted(t))
    draws = [score([i for _ in clusters for i in groups[rng.choice(clusters)]]) for _ in range(repeats)]
    def interval(col):
        vals = sorted(row[col] for row in draws)
        return [vals[round((len(vals)-1)*p)] for p in (.025,.975)]
    return dict(questions=len(tasks),databases=len(groups),seed=1919,repeats=repeats,
                drop_pp=point[0],drop_ci95=interval(0),delta_nll=point[1],nll_ci95=interval(1),
                lost=sum(t[i]['correct']>s[i]['correct'] for i in t),
                gained=sum(t[i]['correct']<s[i]['correct'] for i in t))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('network',type=Path)
    parser.add_argument('--inference',type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_bytes())
    variants = json.loads(args.network.read_bytes())['sql']
    teacher = variants.pop('teacher')
    if args.inference:
        rows = [json.loads(line) for line in args.inference.read_bytes().splitlines()]
        sql, = [r for r in rows if r['event']=='sql']
        variants['packed_inference'] = sql
    print(json.dumps({k:paired_sql(manifest,teacher,v) for k,v in variants.items()},indent=2))
