"""Verify paired validation factorials, without using growth deltas for selection."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from audit_grid import load_grid, KEYS, paired, score, require, BRANCHES
from collections import Counter
from audit_window import bank

GRIDS={"b10":("a22","st"), "b11":("a27","modal"), "b12":("a24","modal"), "b13":("a19","st"), "b14":("a28","modal")}


def verify_map(cell, spec):
    j=cell["job"]
    with np.load(cell["path"]) as data:
        hist=data["route_history"]
    require(hist.shape==(j["steps"]//4,6,spec["width"],4), "window shape")
    require(j["window"]["start"]==j["steps"]//2+1 and
            j["window"]["stop"]==3*j["steps"]//4,"window bounds")
    if j["finish"]=="modal":
        ids=np.array([Counter(row).most_common(1)[0][0]
                      for row in hist[::-1].reshape(len(hist),-1).T]).reshape(hist.shape[1:])
    else:
        require(j["finish"]=="last","mode")
        ids=hist[-1]
    d=dict(spec,tasks=1,ids=ids.tolist())
    require(sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()==j["map_sha"],j["id"])


def audit(root, local):
    plan, mode = GRIDS[local]
    g = load_grid(root,local)
    g.update(load_grid(root,plan,[m+'_'+mode for m in BRANCHES]))
    for k in KEYS:
        paired(*(rows[k] for rows in g.values()))
        source=[]
        for m,rows in g.items():
            j=rows[k]['job']
            require(j['spatial']==(not m.startswith('local_')) and
                    j['growth']==('frequency' in m), m)
            require(j['steps']==160 and j['aug'] and j['contiguous'],m)
            p=root/j["source"]
            source.append(json.loads(p.with_suffix('.json').read_bytes()))
            if (m.startswith("local_") or plan=="a28") and mode!="st":
                require(j['finish']==mode,m)
                verify_map(rows[k],bank(p))
        for field in ('aug_sha','sampled_sha','width','steps'):
            require(len({x.get(field,64) if field=="width" else x[field] for x in source})==1,field)
        require(all(x['steps']==3000 and x['grow']==[200,400] for x in source),'source')
    out={}
    for task in ('c10','c11','all'):
        keys=[k for k in KEYS if task=='all' or k[0]==task]
        pct={m:score(rows,keys)['hard'] for m,rows in g.items()}
        space={m:pct[m+'_'+mode]-pct['local_'+m] for m in BRANCHES}
        out[task]=dict(hard_pct=pct,space=space,
                       interaction=space['frequency']-space['static'])
    return out


if __name__=='__main__':
    print(json.dumps({p:audit(Path(sys.argv[1]),p) for p in (sys.argv[2:] or GRIDS)},indent=2))
