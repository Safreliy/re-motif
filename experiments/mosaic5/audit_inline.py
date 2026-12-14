"""Audit modal transfer replay and individual deletion counts using saved map histories."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from audit_grid import load_grid, paired, require, KEYS
from audit_local import bank, verify_map


def run(root, ledger):
    a=load_grid(root,'a27')
    p=load_grid(root,'p10')
    require(a.keys()==p.keys() and len(a)==4, "methods")
    rows={}
    for m,k in product(a,KEYS):
        x,y=a[m][k],p[m][k]
        paired(x,y)
        for field in ('source','map_sha','logits_sha','window'):
            require(x['job'][field]==y['job'][field],field)
        verify_map(y,bank(root/y['job']['source']))
        with np.load(x['path']) as old,np.load(y['path']) as new:
            require(set(old.files)==set(new.files) and all(np.array_equal(old[f],new[f]) for f in old.files),"arrays")
    for line in ledger.read_text().splitlines():
        row=json.loads(line)
        key=(row['id'],row['kind'],row['usage'])
        require(key not in rows,key)
        rows[key]=row
    expected=set()
    totals={}
    for k,x in a['frequency_modal'].items():
        j=x['job']
        definitions=bank(root/j['source'])['defs']
        owner=list(range(16))
        ancestor=list(range(16))
        children={}
        for i,d in enumerate(definitions,16):
            for port in d:
                children[len(owner)] = [edge[0] for edge in port]
                owner.append(i)
                ancestor.append(ancestor[port[0][0]])
        with np.load(x['path']) as raw:
            history=raw['route_history']
            ids=[Counter(r).most_common(1)[0][0] for r in history[::-1].reshape(40,-1).T]
        counts=Counter()
        def visit(port,level):
            if port>=16:
                counts[owner[port],'nested' if level else 'direct']+=1
                for parent in children[port]:
                    visit(parent,level+1)
        for port in ids:
            visit(port,0)
        for i,usage in product(range(16,16+len(definitions)),('direct','nested')):
            key=(j['id'],i,usage)
            expected.add(key)
            r=rows[key]
            require(r['calls']==counts[i,usage],(key,counts[i,usage],r['calls']))
            require(r['donors']=={str(idx):ancestor[idx] for idx,t in enumerate(owner) if i==t},key)
            require(r['base']==x['count'] and r['n']==len(x['pred']),key)
            require(r['correct']-r['base']==r['gained']-r['lost'],key)
            require(r['gained']+r['lost']<=r['changed'] and (r['calls'] or not r['changed']),key)
            summary=totals.setdefault((k[1],i,usage),Counter())
            summary.update({f:r[f] for f in ('calls','changed','gained','lost','n')})
    require(expected==set(rows),"coverage")
    return dict(replayed=len(a)*len(KEYS),vectors=sum(len(x['pred']) for cells in a.values() for x in cells.values()),
                deletion_trials=len(rows),types=[dict(bank=b,kind=i,mode=u,**t,
                delta_pp=100*(t['gained']-t['lost'])/t['n']) for (b,i,u),t in sorted(totals.items())])


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
