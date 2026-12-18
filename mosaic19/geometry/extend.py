"""Hold dev fixed, vary calibration size. Never overwrite geometry maps."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from .core import centers, sparse, statistics
from .projection import metrics


def compare(small,large,dev,ks=(80,176,192)):
    result = {}
    for k in ks:
        result[k] = {}
        for name,st in [('pilot',small),('full',large)]:
            bank = centers(st,k)
            maps = {s:m for s,m in enumerate(sparse(st['gram'],bank,4),1) if s!=3}
            result[k][name] = metrics(st['gram'],dev['gram'],maps,st['co'].diag())
            result[k][name]['rare_lt8'] = int((st['co'].diag()<8).sum())
    return result


@torch.inference_mode()
def main():
    from mosaic19.model19 import load_experts
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,required=True)
    args = parser.parse_args()
    tag = f'L{args.layer:02d}'
    w = load_experts('model',args.layer,device='cuda')
    stats,inputs,docs = [],[],[]
    for root,split in [('data','calibration'),('data/full','calibration'),('data/full','dev')]:
        path = Path(root)/f'{tag}_{split}.pt'
        batch = torch.load(path,map_location='cpu',weights_only=True)
        assert batch['layer']==args.layer
        docs.append(set(batch['doc']))
        x,ids,p = (batch[k].cuda() for k in ('x','ids','p'))
        inputs.append(dict(path=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           tokens=len(x),documents=len(docs[-1])))
        stats.append(statistics(w,x,ids,p,torch.zeros(len(x),device='cuda',dtype=torch.long)))
    assert docs[0] < docs[1] and docs[1].isdisjoint(docs[2])
    result = dict(inputs=inputs,maps=compare(*stats))
    Path(f'summaries/extend_{tag}.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
