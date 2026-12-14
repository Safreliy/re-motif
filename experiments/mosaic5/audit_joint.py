"""Reconstruct generation-2 usage by bank from a20/a25 source and transfer maps."""
from pathlib import Path
import json
import sys

from hashlib import sha256

import numpy as np
import torch
from audit_grid import KEYS, paired, score, require, load_grid
from audit_factory import generations


def usage(root, rows, bank, archive):
    cell=rows['c10',bank,0]
    path=root/cell['job']['source']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    spec=ck['hard']
    depth=[0]*16
    for definition in spec['defs']:
        add=[1+max(depth[i] for i,_,_ in port) for port in definition]
        depth.extend(add)
    gen2=torch.tensor(depth)==2
    logits=ck['state']['routes'][...,:len(depth)]
    source=logits.argmax(-1)
    require(source.tolist()==spec['ids'], 'source hard IDs')
    prior=logits.mean(0).argmax(-1)
    final=[]
    for k,row in rows.items():
        if k[1]!=bank:
            continue
        stem=row['path'].stem
        if stem not in archive:
            task=torch.load(row['path'].with_suffix('.pt'),map_location='cpu',weights_only=True)
            require(task['hard']['defs']==spec['defs'],'dictionary drift')
            archive[stem]=np.array(task['hard']['ids'],dtype=np.uint8)
        hard=dict(spec,tasks=1,ids=archive[stem].tolist())
        require(sha256(json.dumps(hard,sort_keys=True).encode()).hexdigest()==row['job']['map_sha'],stem)
        final.append(torch.tensor(hard['ids']))
    return {stage:[int(gen2[ids].sum()),ids.numel()] for stage,ids in
            [('source',source),('prior',prior),('final',torch.stack(final))]}


def audit(root, save=None):
    if save:
        archive={}
    else:
        with np.load(Path(__file__).resolve().parents[2]/"docs/mosaic5/audit_joint_maps.npz") as f:
            archive=dict(f)
    torch.set_num_threads(1)
    grids={name:load_grid(root,plan,[name])[name]
           for name,plan in [('gradient','a20'),('shared_gradient','a25')]}
    for k in KEYS:
        paired(*(g[k] for g in grids.values()))
    for bank in range(3):
        logs=[json.loads((root/g['c10',bank,0]['job']['source']).with_suffix('.json').read_bytes())
              for g in grids.values()]
        for j in logs:
            generations(j['lineage'])
            gen=j['lineage'][1]
            require(gen['before_sha']==logs[0]['lineage'][1]['before_sha'] and
                    gen['placement_seed']==1905 and gen['guide_images']==800,'gen2')
            for field in ('sampled_sha','aug_sha','head_sha'):
                require(j[field]==logs[0][field],field)
    result={name:dict(transfer=score(rows),banks=[usage(root,rows,i,archive) for i in range(3)])
            for name,rows in grids.items()}
    require(len(archive)==36,'complete transfer maps')
    if save:
        np.savez_compressed(save,**archive)
    return result


if __name__=='__main__':
    print(json.dumps(audit(*map(Path,sys.argv[1:])), indent=2))
