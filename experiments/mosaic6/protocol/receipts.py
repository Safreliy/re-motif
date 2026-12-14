"""Reconcile operator audit receipts locally, without unpacking individual predictions."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from .coverage import expected
from .raw import check, file_sha


def block(prefix, size):
    return {f'{prefix}s{i:02}' for i in range(size)}


def receipt(data, plans, hashes, stage):
    labels = {'check': {'m20s00'}, 'primary': block('m20',20) | block('m100',5),
              'k20': block('m20',20), 'probe': block('m20',20),
              'counter': block('m20',3) | block('w20',3),
              'controls': set.union(*(block(t,3) for t in ('m20','m100','c20','c100'))),
              'depth': block('u20',3) | block('u100',3)}
    digest = data['inputs_sha256']
    tags = {k.removesuffix('scores.jsonl.gz') for k in digest if k.endswith('scores.jsonl.gz')}
    check(tags and tags <= plans.keys() and len(tags)==data['plans'], 'plan coverage')
    if stage in labels:
        check(tags==labels[stage], 'wrong plan set '+stage)
    else:
        check(stage in ('all','extensions'), 'unknown receipt')
    files = {t+s for t in tags for s in ('scores.jsonl.gz','classes.jsonl.gz')}
    if stage == 'probe':
        files.update(t+'.json.gz' for t in block('t20',20))
    check(digest.keys()==files and data['mismatches']==0, 'file set or mismatches')
    for name, value in digest.items():
        check(len(bytes.fromhex(value))==32 and value==hashes.setdefault(name,value),
              'changed artifact '+name)
    counts = Counter()
    for tag in tags:
        for job in plans[tag].values():
            ext = job['task']=='c10all'
            counts['models'] += 1
            counts['current_logits'] += (10000 if ext else 500)*len(job['steps'])
            counts['retention_logits'] += 0 if ext else 500*len(job['history'])
            counts['candidates'] += job.get('count',0)
    sc = data['scores']
    cl = data['classes']
    check(all(sc[k]==counts[k] for k in counts), 'schedule totals')
    check(0 <= sc['births'] <= sc['selected'] <= min(sc['models'],sc['candidates']), 'edits')
    check(cl['models']==sc['models'] and
          0 <= cl['correct'] <= cl['checkpoint_predictions']==sc['current_logits'], 'classes')
    return tags


def close(a, b):
    check(abs(a-b) < 1e-9, f'inconsistent summary {a} vs {b}')


def panel(table, external):
    methods, effects = table['methods'], table['effects']
    for key, row in effects.items():
        for field in ('by_order','by_seed') if external else ('by_order','by_seed','by_position'):
            close(row['mean'],fmean(x for x in row[field] if x is not None))
        if not external:
            for order, seq in zip(row['by_order'],row['by_order_position'],strict=True):
                close(order, fmean(x for x in seq if x is not None))
    if not external:
        for k, row in methods.items():
            m = row['matrix']
            for i, v in enumerate(row['adapt_position']):
                close(v,m[i][i])
            close(row['adapt'], fmean(row['adapt_position']))
            close(row['probe'], fmean(row['probe_position']))
            close(row['final'], fmean(m[-1]))
            close(row['bwt'], fmean(m[-1][i]-m[i][i] for i in range(7)))
            if k.endswith('C'):
                close(row['forget'],effects['forget_'+k]['mean'])
    for field, key in [('adapt','transfer'), ('probe','transfer_probe')]:
        def val(code):
            r = methods[code]
            return r[field] if external else fmean(r[field+'_position'][1:])
        lr, lc, nr, nc = map(val, ('LR','LC','NR','NC'))
        close(effects[key]['mean'],(lc+nc-lr-nr)/2)
        close(effects[key+'_L']['mean'],lc-lr)
        close(effects[key+'_N']['mean'],nc-nr)
        if field == 'adapt':
            close(effects['inner']['mean'],(nc+nr-lr-lc)/2)
            close(effects['interaction']['mean'],nc-nr-lc+lr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lock',type=Path)
    p.add_argument('schedule',type=Path)
    p.add_argument('receipts',type=Path,nargs='+')
    p.add_argument('--summary', type=Path)
    p.add_argument('--complete',action='store_true',help='require audit-all covering every trainer plan')
    args=p.parse_args()
    plans=expected(args.lock,args.schedule)
    hashes, seen, complete = {}, set(), set()
    for path in args.receipts:
        stage=path.stem.removeprefix('audit-')
        tags=receipt(json.loads(path.read_bytes()),plans,hashes,stage)
        seen.update(tags)
        if stage=='all':
            complete=tags
        print(stage, file_sha(path), len(tags), 'plans')
    if args.complete:
        check(complete==plans.keys(), 'incomplete audit-all')
    if args.summary:
        data=json.loads(args.summary.read_bytes())
        for domain in ('c100','c10all'):
            for table in data[domain].values():
                panel(table,domain=='c10all')
        print('summary', file_sha(args.summary))
    print(len(seen),'unique plans',sum(len(plans[t]) for t in seen),'models',len(hashes),'files')


if __name__ == '__main__':
    main()
