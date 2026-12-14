"""Update completed paired blocks only. No partial-bank estimates."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json

from audit_splits import DOC, manifest, require
from stats_results import MAIN, CONTROLS, TARGETS, EXACT, load, summarize


def block(root,k,controls=False):
    tasks=manifest()['tasks']
    labels=(DOC/'test.json').read_bytes()
    auth=json.loads((DOC/'audit_open.json').read_bytes())
    index=sha256(labels).hexdigest()
    require(index==auth['sha256'],'test split')
    test=(json.loads(labels),index)
    cells=defaultdict(lambda:defaultdict(dict))
    methods=set(MAIN.values()) | (CONTROLS if controls else set())
    for family in ('mvb' if controls else 'm'):
        for b in range(5):
            name=f't{k:03d}{family}{b}'
            for actual,m,key,item in load(root,name,'test',test,tasks,auth['freeze']):
                require(actual==k and key[1]==b and m in methods,'unexpected cell')
                by=cells[tasks[key[0]]['dataset']][m]
                require(key not in by,'duplicate cell')
                by[key]=item
    expected={'c10'} if k==500 else {'c100','c10'}
    require(set(cells)==expected,'domain coverage')
    out={d:summarize(rows,TARGETS if d=='c100' else ('c10all',),k,methods)
         for d,rows in cells.items()}
    if k==0:
        subset={m:{key:r for key,r in rows.items() if key[0] in EXACT}
                for m,rows in cells['c100'].items()}
        out['exact_c100']=summarize(subset,EXACT,500,methods)
        out['exact_c100']['derived_from']='full.c100'
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('k',type=int,choices=(0,20,100,500))
    p.add_argument('--controls',action='store_true')
    args=p.parse_args()
    print(json.dumps(block(args.root,args.k,args.controls),indent=2,sort_keys=True,allow_nan=False))
