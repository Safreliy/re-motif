"""Aggregate verified classes locally with no transfer of individual predictions."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from .analysis import costs, panel
from .errors import compare, read_predictions, read_rows, summarize, transfer_pairs
from .evidence import budget, first_query_index, label, read


def aggregate(root, records, sequences, external=False, predictions=None):
    """Stationary resets are charged once at every logical occurrence."""
    blocks = defaultdict(list)
    for r in records.values():
        if (r['task']=='c10all') == external:
            blocks[label(r)].append(r)
    out = dict(costs={},confusion={},switches={})
    for m, block in sorted(blocks.items()):
        data = costs(block, sequences, external)
        if not external:
            budget(root,block,data)
        data['probe_accuracy'] = float(np.mean([r['accuracy'][0] for r in block]))
        data['adapt_accuracy'] = float(np.mean([r['accuracy'][-1] for r in block]))
        out['costs'][m] = data
        if predictions is not None:
            out['confusion'][m] = summarize(block,predictions)
    if predictions is not None:
        for arch in ('L','N'):
            pairs = transfer_pairs(blocks[arch+'R'],blocks[arch+'C'])
            out['switches'][arch] = compare(pairs,predictions)
    return out


def artifact(root, part, k, n, test=None):
    if part=='trace' and (k!=20 or n!=1 or not test):
        raise ValueError('trace requires --k 20 --seeds 1 --test FILE')
    if not 1<=n<=32:
        raise ValueError('invalid seed count')
    prefixes={'main':'m','control':'mc','trace':'m','depth':'u'}[part]
    prefix=[f'{letter}{k}s{i:02}' for letter in prefixes for i in range(n)]
    files={}
    def include(p):
        files[p.relative_to(root).as_posix()] = sha256(p.read_bytes()).hexdigest()
        return p
    rows=read_rows([include(root/(key+'scores.jsonl.gz')) for key in prefix])
    if any(r['phase']!='test' or r['k']!=k or r['seed'] not in range(n)
           for r in rows.values()):
        raise ValueError('incorrect phase, K or seed')
    predictions=None
    if part in ('main','trace'):
        predictions=read_predictions(rows,[include(root/(key+'classes.jsonl.gz')) for key in prefix])
    if part=='trace':
        results=panel(read(include(root/'trace.json'))['jobs'],rows,predictions,
                      first_query_index(test))
    else:
        for path in sorted({r['parent'] for r in rows.values() if r['pos']==1 and r['parent']}):
            include(root/(path+'.json'))
        seqs=[]
        for order in range(3):
            seq=[]
            for pos in range(1,9):
                tasks={r['task'] for r in rows.values() if r['order']==order and r['pos']==pos}
                if len(tasks)!=1:
                    raise ValueError('mixed or missing task at position')
                seq.append(tasks.pop())
            if sorted(seq)!=[f'c{i}' for i in range(12,20)]:
                raise ValueError('wrong task set')
            seqs.append(seq)
        results=dict(sequences=seqs)
        for ext,dataset in enumerate(('c100','c10all')):
            block = aggregate(root,rows,seqs,bool(ext),predictions)
            if len(block['costs'])!={'main':4,'control':13,'depth':6}[part]:
                raise ValueError('wrong number of methods')
            results[dataset]=block
    return dict(part=part,k=k,seeds=n,rows=len(rows),files=files,results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='results directory')
    p.add_argument('--part',required=True,choices=['main','trace','control','depth'])
    p.add_argument('--k',required=True,type=int,choices=[20,100])
    p.add_argument('--seeds',required=True,type=int)
    p.add_argument('--test',type=Path,help='official test.json (trace only)')
    a=p.parse_args()
    data=artifact(a.root,a.part,a.k,a.seeds,a.test)
    print(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
