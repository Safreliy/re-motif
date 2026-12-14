"""Sensitivity panels for complete preregistered blocks after the primary cutoff."""
import argparse
import json
from pathlib import Path

from . import controls, coverage, load_tasks, orders, panel, pipeline, receipts
from .raw import check, sha
from .stats import REPEATS


def selection(n20, n100, fourth, nc):
    check(20 <= n20 <= 32 and 5 <= n100 <= 32 and 3 <= nc <= 10, 'outside schedule')
    check(not fourth or n20 == 32, 'incomplete K20 before fourth order')
    check(n100 == 5 or fourth, 'incomplete fourth order')
    check(nc == 3 or n100 == 32, 'incomplete K100')
    tags = receipts.block('m20', n20) | receipts.block('m100', n100)
    if fourth:
        tags.update(receipts.block('x20', n20))
    if nc > 3:
        for t in ('c20', 'c100'):
            tags.update(receipts.block(t, nc))
    return sorted(tags)


def compact(table):
    result = {k: table[k] for k in ('seeds','orders')}
    result['methods'] = {k: {f:v for f,v in row.items() if f in ('probe','adapt','forget','final')}
                         for k,row in table['methods'].items()}
    for name in ('effects','transfers','all_tasks'):
        if name in table:
            result[name] = {k: {f:v for f,v in row.items() if f in
                                ('mean','ci95','chain95','by_order')}
                            for k,row in table[name].items()}
    return result


def analyze(rows, n20, n100, fourth, nc, repeats=REPEATS):
    output = {'resamples':repeats, 'c100':{}, 'c10all':{}}
    starts = {}
    for row in rows:
        if row['method']=='growth' and row['pos']==1:
            origin = row['inner'], row['seed']
            check(row['parent_sha']==starts.setdefault(origin,row['parent_sha']), 'different source')
    for k, base, n in ((20,20,n20),(100,5,n100)):
        main = [r for r in rows if r['k']==k and r['method']=='growth']
        extras = [r for r in main if r['order']!=3 and r['seed']>=base]
        groups = {}
        if n > base:
            groups['extra'] = (extras, list(range(base,n)), [0,1,2])
            groups['pooled'] = ([r for r in main if r['order']!=3], list(range(n)), [0,1,2])
        if k==20 and fourth:
            groups['fourth'] = ([r for r in main if r['order'] in (-1,3)], list(range(n)), [3])
            groups['pooled4'] = (main, list(range(n)), [0,1,2,3])
        for key in ('c100','c10all'):
            output[key][str(k)] = {}
        for name, (sub,seeds,seq) in groups.items():
            tables = panel.summarize(sub,seeds,seq,external=True,repeats=repeats)
            for key,table in tables.items():
                receipts.panel(table,key=='c10all')
                output[key][str(k)][name] = compact(table)
        if nc>3:
            for name,start in [('controls_extra',3),('controls_pooled',0)]:
                seeds = list(range(start,nc))
                sub = [r for r in rows if r['k']==k and r['seed'] in seeds and r['order']!=3]
                seqs = orders()[:3]
                index = controls.verify(sub,seqs,seeds)
                for key in ('c100','c10all'):
                    table = controls.build(index,seeds,seqs,external=key=='c10all',repeats=repeats)
                    output[key][str(k)][name] = compact(table)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/mosaic6/results'))
    p.add_argument('--out',type=Path,default=Path('scratch/independent'))
    p.add_argument('--lock',type=Path)
    p.add_argument('--schedule',type=Path)
    p.add_argument('--n20',type=int,required=True)
    p.add_argument('--n100',type=int,default=5)
    p.add_argument('--fourth',action='store_true')
    p.add_argument('--controls',type=int,default=3)
    args=p.parse_args()
    group = (args.n20,args.n100,args.fourth,args.controls)
    plans = coverage.expected(args.lock or args.root/'lock.json',args.schedule or args.root/'schedule.zip')
    tasks = load_tasks('docs/mosaic5/splits.json')
    rows,audit = pipeline.validate(plans,args.root,selection(*group),tasks)
    result = analyze(rows,*group)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('extensions',result), ('audit-extensions',audit)]:
        raw = (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
        tmp = args.out/(name+'.partial')
        tmp.write_bytes(raw)
        tmp.replace(args.out/(name+'.json'))
        print(name,len(raw),sha(raw))


if __name__=='__main__':
    main()
