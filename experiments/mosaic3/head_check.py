"""Independent CIFAR20 post-hoc head check from original images and RTX weights."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import recount, stats
else:
    import recount, stats


def quantize(x):
    x = np.asarray(x, dtype=np.float32)
    scale = np.maximum(np.max(np.abs(x)), np.float32(1e-12))/np.float32(7)
    return (np.rint(x/scale).clip(-7,7)*scale).astype(np.float64)


def compare(images, controls, heads, damage=None):
    source = {r['id']:r for r in recount.read_jobs(controls) if r['method']=='head'}
    if damage:
        main = [r for r in recount.read_jobs(controls.parent/'main')
                if r['method']=='hl' and r['phase']=='test' and r['shot']==20]
        stats.cube(main+list(source.values()), ['hl','head'])
        counts = {r['id']:r for r in recount.read_jobs(damage/'raw.jsonl.gz') if r['method']=='hl'}
        hl = np.full((4,20,5), np.nan)
        for r in main:
            entry = counts.pop(r['id'])
            if entry['gpu_hash']!=r['pred_hash'] or r['n']!=500:
                raise ValueError('HL pairing')
            hl[r['task']-16,r['seed']-200,r['rep']] = entry['quant']['q4_head']*.2
        if counts:
            raise ValueError('extra HL rows')
    scores = np.full((4,20,5,3), np.nan)
    changed = [0, 0, 0]
    mismatches, digest = [], {}
    for model in recount.read_jobs(heads):
        k = model['id']
        r = source.pop(k)
        x, y, ids = recount.query(images, 'cifar', r['task'], 'test', 64)
        sha = lambda array: hashlib.sha256(array.tobytes()).hexdigest()
        if sha(ids.astype('<i8')) != r['query']['ids_hash']:
            raise ValueError('query '+k)
        prior = np.frombuffer(base64.b64decode(r['pred_b64']), dtype=np.uint8)
        if sha(prior) != r['pred_hash'] or not model['match'] or model['pred_hash'] != sha(prior):
            raise ValueError('RTX repeat differs from original archive '+k)
        w,b = [np.asarray(model[f], dtype=np.float32) for f in ('head','bias')]
        if w.shape != (64,5) or b.shape != (5,) or not all(np.isfinite(t).all() for t in (w,b)):
            raise ValueError(k)
        raw = np.argmax(x.astype(float) @ w+b, axis=1).astype(np.uint8)
        q = np.argmax(x.astype(float) @ quantize(w)+quantize(b), axis=1).astype(np.uint8)
        if not np.array_equal(prior,raw):
            mismatches.append([k, ids[prior!=raw].tolist()])
        for i, diff in enumerate((prior!=raw,raw!=q,prior!=q)):
            changed[i] += int(diff.sum())
        digest[k] = sha(q)
        scores[r['task']-16,r['seed']-200,r['rep']] = [
            100*(z==y).mean() for z in (prior, raw, q)]
    if source or not np.isfinite(scores).all():
        raise ValueError('incomplete archive')
    return dict(hl_minus_direct_q4_pp=stats.interval(hl-scores[...,2]) if damage else None,
                queries=500*len(digest), repeated_rtx_hashes=len(digest),
                fp32_cpu_differences=mismatches, changed=dict(zip(
                    ('rtx_cpu','cpu_q4','rtx_q4'),changed)),
                percent=dict(zip(('rtx','cpu','q4'),scores.mean(axis=(0,1,2)).tolist())),
                paired_loss_cpu_pp=stats.interval(scores[...,1]-scores[...,2]),
                paired_loss_rtx_pp=stats.interval(scores[...,0]-scores[...,2]),
                q4_sha256=hashlib.sha256(''.join(digest[k] for k in sorted(digest)).encode()).hexdigest())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('images','controls','heads'):
        p.add_argument(field,type=Path)
    p.add_argument('--damage',type=Path)
    args = p.parse_args()
    print(json.dumps(compare(**vars(args)),indent=2))
