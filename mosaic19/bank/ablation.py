"""Compare full and diagonal-only predictions with identical trained weights."""
import argparse
import csv
import json
import sys
from pathlib import Path
from .analyze import paired, FP8


def summary(log):
    z=log['trained']
    d=log['trained_no_sharing']
    lo,hi=paired(d['docs'],z['docs'])
    return dict(name=Path(log['path']).stem,layer=log['args']['layer'],
                dev=log['inputs']['dev']['sha256'],docs=len(z['docs']),
                bytes=sum(log['payload'].values()),ratio=FP8/sum(log['payload'].values()),
                diagonal_raw=log['quant_pruned']['moe_nmse'],
                sparse_raw=log['initial']['moe_nmse'],
                diagonal_trained=d['moe_nmse'],sparse_trained=z['moe_nmse'],
                delta=z['moe_nmse']-d['moe_nmse'],lo=lo,hi=hi,
                expert_diagonal=d['expert_nmse'],expert_sparse=z['expert_nmse'],
                sha256=log['sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    writer=None
    for path in sorted(args.root.glob('bank_*.json')):
        log=json.loads(path.read_text(encoding='utf8'))
        if 'trained_no_sharing' not in log:
            continue
        item=summary(log)
        if writer is None:
            writer=csv.DictWriter(sys.stdout,fieldnames=list(item),lineterminator='\n')
            writer.writeheader()
        writer.writerow(item)
