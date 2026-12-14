"""Verify prediction digests, then summarize class confusions and paired damage."""
from base64 import b64decode
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np


def read_rows(paths):
    rows = {}
    for path in paths:
        path = Path(path)
        op = gzip.open if path.suffix=='.gz' else open
        with op(path,'rt',encoding='utf8') as f:
            for line in f:
                r = json.loads(line)
                if r['name'] in rows:
                    raise ValueError('duplicate '+r['name'])
                rows[r['name']] = r
    return rows


def truth(row):
    """protocol.raw.query orders examples by local class and verifies the IDs."""
    n = 10 if row['task']=='c10all' else 5
    size = 1000 if n==10 else (150 if row['phase']=='hold' else 100)
    return np.repeat(np.arange(n), size)


def decode(row, value):
    raw = b64decode(value, validate=True)
    if hashlib.sha256(raw).hexdigest()!=row['predictions'][row['task']]:
        raise ValueError('class stream digest differs '+row['name'])
    expected = truth(row)
    pred = np.frombuffer(raw,np.uint8).reshape(len(row['steps']),len(expected))
    if pred.max()>expected[-1]:
        raise ValueError('invalid predicted class')
    acc = (pred==expected).sum(1)*100/len(expected)
    if not np.allclose(acc,row['accuracy'],atol=1e-7,rtol=0):
        raise ValueError('hit count mismatch')
    return pred[[0,-1]]


def read_predictions(rows, paths):
    result = {}
    for path in paths:
        with gzip.open(path,'rt',encoding='utf8') as f:
            for line in f:
                name, value = json.loads(line)
                if name in result:
                    raise ValueError('duplicate prediction stream')
                result[name] = decode(rows[name], value)
    if set(result)!=set(rows):
        raise ValueError('missing predictions')
    return result


def confusion(y, pred):
    """Rows = true local label, columns = predicted label."""
    n = int(y.max())+1
    return np.bincount(y*n+pred,minlength=n*n).reshape(n,n)


def summarize(rows, pred):
    mats = {}
    for r in rows:
        task = r['task']
        y = truth(r)
        pair = np.stack([confusion(y,p) for p in pred[r['name']]])
        if task not in mats:
            mats[task] = np.zeros_like(pair)
        mats[task] += pair
    return {task:dict(probe=a.tolist(), adapt=b.tolist()) for task,(a,b) in sorted(mats.items())}


def compare(pairs, pred):
    """Paired outcomes for pre-update probe and after adaptation."""
    result = defaultdict(lambda: np.zeros((2,5), np.int64))
    count = 0
    for r,c in pairs:
        for key in ('seed','task','phase','support_sha','k'):
            if r[key]!=c[key]:
                raise ValueError('mismatched '+key)
        count += 1
        y = truth(r)
        a,b = pred[r['name']],pred[c['name']]
        for dest in (c['task'], 'all'):
            result[dest] += np.stack([
                ((a==y)&(b!=y)).sum(1), ((a!=y)&(b==y)).sum(1),
                ((a!=y)&(b!=y)&(a!=b)).sum(1), (a==y).sum(1),
                np.full(2,len(y))],1)
    if count==0:
        raise ValueError('no matched predictions')
    names = ('lost', 'gained', 'changed_wrong', 'base_correct', 'n')
    return {task:{stage:dict(zip(names, row.tolist())) for stage,row in zip(('probe','adapt'),values)}
            for task,values in sorted(result.items())}


def transfer_pairs(reset, cum):
    unique = {(r['seed'],r['task']): r for r in reset}
    if len(reset)!=len(unique):
        raise ValueError('duplicate reset pair')
    return [(unique[c['seed'],c['task']],c) for c in cum if c['pos']!=1]
