"""Reconstruct endpoint accuracies and transfer independently from confusion tables."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .receipts import close
from .raw import check


def check_main(data, report, receipt):
    k, seeds = str(data['k']), data['seeds']
    check(data['rows']==seeds*72, 'stage coverage')
    digests = receipt['inputs_sha256']
    shared = {f'm{k}s{s:02}{kind}.jsonl.gz' for s in range(seeds) for kind in ('scores','classes')}
    sources = {f'ms{s:02}/{kind}{s}.json' for s in range(seeds) for kind in ('identity','silu')}
    check(data['files'].keys()==shared | sources, 'unexpected files')
    check(all(digests[key]==data['files'][key] for key in shared), 'input SHA')
    out = {}
    for domain in ('c100','c10all'):
        sub = data['results'][domain]
        table = report[domain][k]
        check(table['sequences']==data['results']['sequences'], 'order')
        ext = domain=='c10all'
        out[domain] = {}
        for method, row in table['methods'].items():
            for stage in ('probe','adapt'):
                a = np.array([v[stage] for v in sub['confusion'][method].values()])
                check(a.shape == ((1,10,10) if ext else (8,5,5)), 'shape')
                check((a>=0).all() and np.unique(a.sum(axis=-1)).size==1, 'unbalanced')
                accuracy = a.trace(axis1=1,axis2=2).sum()*100/a.sum()
                close(accuracy, row[stage])
                close(accuracy, sub['costs'][method][stage+'_accuracy'])
        for family in ('L','N'):
            pairs = sub['switches'][family]
            for stage in ('probe','adapt'):
                counts = Counter()
                for task, part in pairs.items():
                    if task=='all':
                        continue
                    values=part[stage]
                    counts.update(values)
                    if not ext:
                        key = ('transfer_' if stage=='adapt' else 'transfer_probe_')+family
                        close(100*(values['gained']-values['lost'])/values['n'],
                              table['effects'][key]['by_task'][task]['mean'])
                check(counts==pairs['all'][stage], 'inconsistent totals')
                n = counts['n']
                check(n==seeds*3*(10000 if ext else 7*500), 'comparison count')
                for idx, hits in [('R',counts['base_correct']),
                                  ('C',counts['base_correct']+counts['gained']-counts['lost'])]:
                    row = table['methods'][family+idx]
                    close(hits*100/n,row[stage] if ext else np.mean(row[stage+'_position'][1:]))
                changes = counts['gained']+counts['lost']+counts['changed_wrong']
                out[domain][family+'_'+stage] = dict(changed_pct=100*changes/n,
                    difference_pp=100*(counts['gained']-counts['lost'])/n, **counts)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('audit', type=Path)
    p.add_argument('aggregates', type=Path,nargs='+')
    args=p.parse_args()
    data, audit = (json.loads(p.read_bytes()) for p in [args.summary,args.audit])
    results, seen = {}, {}
    for path in args.aggregates:
        blob=json.loads(path.read_bytes())
        check(str(blob['k']) not in results, 'duplicated panel')
        for name, digest in blob['files'].items():
            check(digest==seen.setdefault(name,digest),'inconsistent file across panels '+name)
        results[str(blob['k'])]=check_main(blob,data,audit)
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
