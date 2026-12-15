"""Separate PG challenge only. Reuse B3 maps trained before the extra questions existed."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .bench import base,dump,evaluate,read,tokenize
from .check_switch import contrast
from .packed import load,sha
from .switch import SEEDS,install,read_json


def score_data(args,tok):
    rows = read(args.questions)
    docs = read(args.data/'pg'/'docs.jsonl')
    index = np.load(args.cache/'pg'/'docs.npy')
    if len(index)!=len(docs) or not rows or len(set(r['id'] for r in rows))!=len(rows):
        raise ValueError('invalid dataset')
    order = sorted(range(len(rows)),key=lambda k:len(rows[k]['text']))
    chunks = [tokenize(tok,[rows[i]['text'] for i in order[start:start+64]])
              for start in range(0,len(rows),64)]
    return {'pg':(docs,rows,index,chunks,np.argsort(order))}


def stats(folder):
    by_language = {}
    for language in sorted(set(row['lang'] for row in read(folder/'base.pg.jsonl'))):
        comparisons = {}
        for name in ('foreign_{seed}','mixed_{seed}','fixed','base'):
            comparisons[name] = contrast(folder,'pg','own_{seed}',name,language=language)
        by_language[language] = comparisons
    return by_language


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--questions',type=Path,default=Path('data/pg/challenge.jsonl'))
    p.add_argument('--model',default=r'D:\MosaicVIII\bge-m3')
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--out',type=Path,default=Path('ab/b'))
    args = p.parse_args()
    if 'test' in args.questions.stem.lower():
        p.error('challenge questions only')
    torch.manual_seed(808)
    torch.set_float32_matmul_precision('highest')
    out = args.out/'challenge'
    root = args.out/'switch'
    lock = read_json(root/'selection.json')
    if (sha(root/'deploy'/'bank.pt')!=lock['bank_sha256']
            or sha(args.data/'pg'/'docs.jsonl')!=lock['indices']['pg']['docs']
            or sha(args.cache/'pg'/'docs.npy')!=lock['indices']['pg']['index']):
        raise ValueError('wrong model, corpus or index')
    teacher,tok = base(args)
    data = score_data(args,tok)
    manifest = dict(question_sha256=sha(args.questions),bank_sha256=lock['bank_sha256'],maps={})
    metrics = dict(base=evaluate(teacher,data,out,'base'))
    del teacher
    model,_ = load(root/'deploy')
    metrics['fixed'] = evaluate(model,data,out,'fixed')
    for seed in SEEDS:
        for name,src in [('own',f'pg_0_{seed}'),('foreign',f'fiqa_0_{seed}'),('mixed',f'mixed_{seed}')]:
            path = args.out/'domain'/'maps'/f'{src}.u16'
            label = f'{name}_{seed}'
            manifest['maps'][label] = dict(sha256=sha(path),file=path.name)
            install(model,path.read_bytes())
            metrics[label] = evaluate(model,data,out,label)
    install(model,(root/'maps'/'fixed.u16').read_bytes())
    metrics['return'] = evaluate(model,data,out,'return')
    if metrics['fixed']!=metrics['return']:
        raise RuntimeError('map restoration mismatch')
    dump(out/'summary.json',dict(manifest=manifest,metrics=metrics,paired=stats(out)))


if __name__=='__main__':
    main()
