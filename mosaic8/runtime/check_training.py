"""Recompute development scores from the exported top 50 and original qrels."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile


def verify(root, data):
    known={}
    for domain in ['pg','fiqa']:
        queries=(data/domain/'dev.jsonl').read_text(encoding='utf8').splitlines()
        known[domain]={q['id']:set(q['pos']) for q in map(json.loads,queries)}
        if len(queries)!=len(known[domain]): raise ValueError('duplicate queries')
    discounts=[1/math.log2(i+2) for i in range(10)]
    files={}
    with (root/'training_dev.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for kind in ('rank','map'):
            name=row[kind+'_archive']
            if not name: raise ValueError('missing archive '+row[kind+'_path'])
            files.setdefault(name,{})[row[kind+'_path']]=(kind,row)
    total=maps=ranks=0
    for name, paths in files.items():
        with tarfile.open(root/name,mode='r|gz') as t:
            for member in t:
                if member.name not in paths: continue
                kind,row=paths.pop(member.name)
                raw=t.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest()!=row[kind+'_sha256']:
                    raise ValueError('incorrect sha256 '+member.name)
                if kind=='map':
                    maps+=1
                    continue
                ranks+=1
                queries=known[row['domain']]
                seen=set()
                ndcg=recall=0.
                for q in map(json.loads,raw.splitlines()):
                    qid=q['id']
                    ordered=q['ranked']
                    if qid in seen or len(ordered)!=50 or len(set(ordered))!=50:
                        raise ValueError('invalid top 50 '+member.name)
                    seen.add(qid)
                    pos=queries[qid]
                    ndcg+=sum(weight for doc,weight in zip(ordered,discounts) if doc in pos)/sum(discounts[:len(pos)])
                    recall+=len(pos.intersection(ordered))/len(pos)
                if seen!=queries.keys() or len(seen)!=int(row['n_dev']):
                    raise ValueError('missing queries '+member.name)
                total+=len(seen)
                for score,k in [(ndcg,'ndcg10'),(recall,'recall50')]:
                    if abs(score/len(seen)-float(row[k]))>1e-10:
                        raise ValueError('inconsistent '+k+' '+member.name)
        if paths: raise ValueError('missing payloads '+name)
    if maps!=len(rows) or ranks!=len(rows): raise ValueError('duplicate rows in catalog')
    return dict(maps=maps,rank_files=ranks,query_rows=total,documents_per_query=50)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path('mosaic8/results'))
    p.add_argument('--data',type=Path,default=Path('data'))
    args=p.parse_args()
    print(json.dumps(verify(args.results,args.data)))
