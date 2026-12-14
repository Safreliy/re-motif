"""Check the source plan, locked matrix design and hidden-query partition."""
from pathlib import Path
import json
import sys
from itertools import product
from audit_splits import MANIFEST_SHA, manifest, require
from stats_results import MAIN


def verify(source, query):
    b=json.loads(source.read_bytes())
    q=json.loads(query.read_bytes())
    for p in (b,q):
        if isinstance(p,dict):
            require(p['splits']==MANIFEST_SHA and p['deterministic'] and
                    not {'freeze_commit','test_sha256'}.intersection(p),'scope')
    jobs=q if isinstance(q,list) else q['jobs']
    tasks=manifest()['tasks']
    seen=set()
    for task in ('c10','c11'):
        t=tasks[task]
        c=t['confirm']
        ids=set(sum(c,[]))
        require([len(x) for x in c]==[100]*5 and len(ids)==500 and not seen.intersection(ids),'confirm ids')
        for matrix in [t['fit'],t['hold'],*t['support'].values()]:
            require(not ids.intersection(sum(matrix,[])),'leakage')
        seen.update(ids)
    require(len(b['jobs'])==20 and len(jobs)==120,'size')
    for m,i in product(MAIN,range(5)):
        key='s_'+m+'_'+str(i)
        flags=dict(bank=i,spatial=not m.startswith('local_'),growth=m.endswith('frequency'),aug=True)
        expected=dict(id=key,method='source',width=64,pyramid=True,steps=3000,grow=[200,400],
                      factory=dict(mode='frequency',audit=True),**flags)
        require(expected in b['jobs'],expected)
        for task,r in product(('c10','c11'),range(3)):
            row=dict(id=f'{m}_{task}_100_{i}_{r}',method=m,task=task,k=100,support=r,split='confirm',
                     source='b50/'+key+'.pt',steps=160,contiguous=True,epochs=False,finish='modal',**flags)
            require(row in jobs,row)
    return dict(banks=len(b['jobs']),jobs=len(jobs),unique_queries=len(seen),support_k=100)


if __name__=='__main__':
    print(json.dumps(verify(*map(Path,sys.argv[1:]))))
