"""Incremental verification for a single test plan or any completed block."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_grid import paired
from audit_splits import DOC, manifest, require
from stats_results import load, MAIN


def audit(root,names):
    sealed=json.loads((DOC/'audit_plans.json').read_bytes())
    tasks=manifest()['tasks']
    raw=(DOC/'test.json').read_bytes()
    cases,signature=json.loads(raw),sha256(raw).hexdigest()
    require(signature==sealed['index'],'index signature')
    output={}
    for name in names:
        expected=sealed['plans'][name]
        require(name not in output,'duplicate plan')
        require(expected['sha256']==sha256((root/(name+'.plan')).read_bytes()).hexdigest(),name)
        seen=set()
        groups=defaultdict(list)
        numbers=defaultdict(list)
        for k,method,key,cell in load(root,name,'test',(cases,signature),tasks,sealed['freeze']):
            require(k==int(name[1:4]) and key[1]==int(name[-1]),name)
            require((method,key) not in seen,'duplicate cell')
            seen.add((method,key))
            if method in MAIN.values():
                groups[key].append(cell)
            job=cell['job']
            n=job['n']
            numbers[tasks[key[0]]['dataset']].append(n)
        for key,rows in groups.items():
            require(len(rows)==4,'matrix count')
            paired(*rows)
        require(len(seen)==expected['jobs'],name)
        output[name]=dict(jobs=len(seen),matrix_cells=len(groups),predictions=sum(sum(x) for x in numbers.values()),
                          by_dataset={ds:sum(x) for ds,x in numbers.items()})
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('plans',nargs='*')
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.plans or list(json.loads((DOC/'audit_plans.json').read_bytes())['plans'])),indent=2))
