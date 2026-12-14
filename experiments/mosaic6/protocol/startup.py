"""Summarize time-zero CNN measurements and exact pair exclusion counts by task."""
import json
from pathlib import Path

from . import controls, orders
from .panel import read_rows
from .raw import check, file_sha


def report(root, primary, reference):
    files=[root/f'{kind}{k}s{s:02}scores.jsonl.gz'
           for k in (20,100) for kind in ('m','c') for s in range(3)]
    for f in files:
        check(file_sha(f)==primary['inputs_sha256'][f.name], 'wrong control stream')
    results={}
    for k in (20,100):
        rows=[r for r in read_rows(files) if r['k']==k]
        seqs=orders()[:3]
        ix=controls.verify(rows,seqs,list(range(3)))
        group={}
        for task in sorted(seqs[0])+['c10all']:
            first, exclusions=[],0
            for s in range(3):
                cnn=ix['cnn',s,-1,task]['times']
                first.append(cnn[0])
                for o in range(3):
                    nc=ix['NC',s,o,task]['times']
                    budget=min(cnn[-1],nc[-1])
                    if max(cnn[0],nc[0])>budget:
                        check(cnn[0]>budget,'exclusion driven by NC')
                        exclusions+=1
            group[task]=dict(first_cnn_min=min(first),first_cnn_max=max(first),
                             excluded=exclusions,logical=9,unique_cnn=3)
        for domain in ('c100','c10all'):
            pair=reference[domain][str(k)]['cnn']
            skipped=sum(v['excluded'] for task,v in group.items()
                        if (task=='c10all')==(domain=='c10all'))
            check(skipped==pair['n']-pair['matched'],'coverage discrepancy')
        results[str(k)]=group
    return results


if __name__=='__main__':
    root=Path('experiments/mosaic6/results')
    folder=Path('docs/mosaic6/protocol')
    print(json.dumps(report(root,json.loads((folder/'audit-controls.json').read_bytes()),
                            json.loads((folder/'pairtime.json').read_bytes())),indent=2))
