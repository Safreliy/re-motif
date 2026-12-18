"""Pinned DP plans and a separate quality-only entry for the selected pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

PLANS = {
    'm8': 'b3555401b6b01f61c1b826e1a761cda4ddf457d667ed4e2b83cf55e4a2ab622e',
    'm12': '24dca25b246a161f1dbf0588177cae49815d747c6a914af57c88a6fe91045165',
}
PLAN_BYTES = {'m8': 10693859575, 'm12': 10693515576}
BANK = 'K176_S2_R0_all_q4x131'


def plan_file(name, root=Path('summaries')):
    path = root / f'dp_plan_{name}.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLANS[name]:
        raise ValueError(f'Unexpected SHA256 for {name}')
    bits = json.loads(raw)
    if set(bits) != {str(i) for i in range(40)} or any(
        len(row) != 256 or any(type(q) is not int or q not in (0,2,3,4,5,6) for q in row)
        for row in bits.values()
    ):
        raise ValueError('Invalid DP6 plan')
    return path


def check_inputs(args, source, emit):
    variant = 'bank40' if args.bank else args.dp_plan
    receipt = source.freeze([Path('summaries')],[variant])
    item = receipt['variants'][variant]
    if source.sha(Path(args.model)/'tokenizer.json') != receipt['tokenizer']:
        raise ValueError('Unexpected tokenizer')
    if args.bank:
        if args.bank != BANK or len(item['banks']) != 40:
            raise ValueError('Unexpected bank')
        for i in range(40):
            path = Path('runs/bank')/f'L{i:02}_{BANK}.pt'
            if source.sha(path) != item['banks'][path.as_posix()]:
                raise ValueError(f'Unexpected bank at layer {i}')
    elif item['sha256'] != PLANS[variant]:
        raise ValueError('Unexpected plan receipt')
    emit('frozen_inputs',receipt=receipt,sha256=hashlib.sha256(
        json.dumps(receipt,sort_keys=True).encode()).hexdigest())


def evaluate(model, head, emit, split, source, device='cuda'):
    import torch
    from .scoring import score
    seen = set()
    totals = {}
    for corpus, doc, tokens, sha in source.documents(split):
        if corpus not in ('pilot','prose') or doc in seen or not 2 <= len(tokens) <= 256:
            raise ValueError('Unexpected document')
        seen.add(doc)
        ids = torch.tensor([tokens], dtype=torch.long)
        if hashlib.sha256(ids.numpy().astype('<i4').tobytes()).hexdigest() != sha:
            raise ValueError(f'Token digest mismatch for {doc}')
        ids = ids.to(device)
        h = model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
        metrics = score(head,h,ids)
        emit(split,corpus=corpus,id=doc,**metrics)
        stats = totals.setdefault(corpus,dict(nll=0.,targets=0,correct=0))
        for key in stats:
            stats[key] += metrics[key]
    if set(totals) != {'pilot','prose'}:
        raise ValueError('Incomplete corpus pair')
    for corpus, stats in totals.items():
        emit('total',corpus=corpus,**stats,ppl=math.exp(stats['nll']/stats['targets']),
             accuracy=stats['correct']/stats['targets'])

    def predict(ids, choices):
        prompt = torch.tensor([ids],device=device)
        last = model(input_ids=prompt,use_cache=False).last_hidden_state[0,-1]
        return (head.rows(torch.tensor(choices,device=device)) @ last).float().tolist()

    emit('sql',**source.sql_score(source.sql_tasks(split),predict))


def arguments(variant, hot, split):
    tag = f'frozen_{split}_{variant}_compact' + ('hot' if hot else '')
    args = ['--ordered-bank','--dense','4','--ple','1','--compact-ple','--allocator-guard',
            '--sliced-attn','--chunk','256','--tag',tag,'--sql','--prose','--contexts']
    if hot:
        args.append('--hot')
    return args + (['--bank',BANK] if variant=='k176' else ['--dp','--dp-plan',variant])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('variant',choices=['k176',*PLANS])
    p.add_argument('--hot',action='store_true')
    p.add_argument('--split',choices=['dev','test'],default='dev')
    p.add_argument('--release',help='Explicit conductor release reference for held-out scoring')
    a = p.parse_args()
    if a.split != 'dev' and not a.release:
        p.error('Held-out evaluation is closed pending conductor release')
    from .run import main
    main(arguments(a.variant,a.hot,a.split), frozen_split=a.split, release=a.release)
