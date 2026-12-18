"""Paired document bootstrap on small dev summaries, no GPU or weights needed."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

# FP8 expert payload plus FP32 block scales, excluding safetensors headers.
FP8 = 256 * 3 * (2048*512 + 4*16*4)


def paired(before, after, index=2, draws=5000, seed=1919):
    assert before.keys()==after.keys()
    keys=sorted(before,key=int)
    rng=random.Random(seed)
    ratios=[]
    for k in keys:
        # CUDA index_add_ sums may differ in low bits.
        assert abs(before[k][index+1]-after[k][index+1]) <= 1e-5*before[k][index+1]
    for _ in range(draws):
        sample=rng.choices(keys,k=len(keys))
        denom=sum(before[k][index+1] for k in sample)
        if denom:
            ratios.append(sum(after[k][index]-before[k][index] for k in sample)/denom)
    if not ratios:
        raise ValueError('zero denominator in all draws')
    ratios.sort()
    return [ratios[round((len(ratios)-1)*p)] for p in (.025,.975)]


def row(log):
    a=log['args']
    b,z=log['initial'],log['trained']
    lo,hi=paired(b['docs'],z['docs'])
    payload=sum(log['payload'].values())
    def stratum(key):
        n,num,den=z.get('strata',{}).get(key,[0,0,0])
        return num/den if n and den else None
    return dict(name=Path(log['path']).stem,layer=a['layer'],seed=a['seed'],
                steps=a['steps'],lr=a['lr'],k=a['k'],slots=a['s'],rank=a['rank'],
                dev_sha=log['inputs']['dev']['sha256'],docs=len(z['docs']),
                identity=log['identity']['expert_nmse'],
                pruned=log.get('pruned',{}).get('moe_nmse'),
                before=b['moe_nmse'],after=z['moe_nmse'],
                delta=z['moe_nmse']-b['moe_nmse'],delta_lo=lo,delta_hi=hi,
                expert=z['expert_nmse'],expert_p99=z['p99_expert_nmse'],
                rare=stratum('rare'),frequent=stratum('frequent'),unseen=stratum('unseen'),
                trainable=log['trainable'],payload=payload,serialized=log['bytes'],
                compression=FP8/payload,seconds=log['train_seconds'],
                allocated=log['allocated'],reserved=log['reserved'],sha256=log['sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    writer=None
    for path in sorted(args.root.glob('bank_*.json')):
        item=row(json.loads(path.read_text(encoding='utf8')))
        if writer is None:
            writer=csv.DictWriter(sys.stdout,fieldnames=list(item))
            writer.writeheader()
        writer.writerow(item)
    if writer is None:
        raise SystemExit('no bank summaries')
