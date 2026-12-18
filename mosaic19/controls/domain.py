"""DP6: equal-volume technical and mixed-domain calibration. No dev/test inputs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import torch
from . import predict, quant_budget
from .allocate import allocate,cost
from .dp_plan import save
from .packed_dp import STEPS


KEYS = ('x','ids','p','y','token','pos')
TECH = [str(i) for i in range(200000,200008)]
BOOKS = [str(i) for i in range(250000,250004)]
SETS = {'t8':TECH,'m8':TECH[:4]+BOOKS}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def subset(data,base,docs):
    ids = list(map(str,data['doc']))
    assert ids==[doc for doc in TECH+BOOKS for _ in range(256)]
    assert ids[:1024]==list(map(str,base['doc']))
    choose = torch.tensor([i for i,d in enumerate(ids) if d in docs])
    assert len(choose)==2048 and [ids[i] for i in choose.tolist()[::256]]==docs
    sig = hashlib.sha256()
    result = []
    for k in KEYS:
        assert len(data[k])==3072 and torch.equal(data[k][:1024],base[k]), k
        values = data[k].index_select(0,choose).contiguous()
        sig.update(memoryview(values.view(torch.uint8).numpy()))
        if k in ('x','ids','p','y'):
            result.append(values)
    return result,sig.hexdigest()


def loss(pred,y,p,ids):
    err = (pred.float()-y.float()).square().sum(-1)*p.float().square()
    return torch.zeros(256,dtype=torch.float64).scatter_add_(
        0,ids.flatten().cpu(),err.flatten().cpu().double())


def solve(weights,items):
    num = sum(w.numel() for w in weights)
    losses = {tag:{0:loss(torch.zeros_like(y),y,p,ids)} for tag,(_,ids,p,y) in items.items()}
    for q,steps in STEPS.items():
        ws,_ = quant_budget(weights,num*q//8+2*num//128,128,steps)
        for tag,(x,ids,p,y) in items.items():
            losses[tag][q] = loss(predict(ws,x,ids),y,p,ids)
        del ws
    return {tag:allocate(rows,5440) for tag,rows in losses.items()}


@torch.inference_mode()
def run():
    from mosaic19.model19 import load_experts
    torch.set_num_threads(1)
    root = Path('summaries')
    records = {tag:root/f'dp_calibration_{tag}.json' for tag in SETS}
    rows = {tag:json.loads(path.read_bytes()) if path.exists() else {} for tag,path in records.items()}
    for layer in range(40):
        start = time.perf_counter()
        key = str(layer)
        path = Path(f'data/domain/L{layer:02}_calibration.pt')
        basepath = Path(f'data/L{layer:02}_calibration.pt')
        sha,original = digest(path),digest(basepath)
        if not all(key in r and r[key]['calibration_sha256']==sha and
                   r[key]['original_sha256']==original for r in rows.values()):
            data,base = [torch.load(src,map_location='cpu',weights_only=True) for src in (path,basepath)]
            assert data['layer']==base['layer']==layer
            items,hashes = {},{}
            for tag,docs in SETS.items():
                selected,hashes[tag] = subset(data,base,docs)
                items[tag] = [v.cuda() for v in selected]
            del data,base,selected
            plans = solve(load_experts('model',layer,device='cuda'),items)
            for tag,bits in plans.items():
                ids = items[tag][1].cpu()
                assert sum(map(cost,bits))<=5440
                rows[tag][key] = dict(bits=bits,counts=dict(Counter(bits)),n=len(ids),
                                     docs=SETS[tag],calibration_sha256=sha,original_sha256=original,
                                     subset_sha256=hashes[tag],dropped=int((torch.tensor(bits)[ids]==0).sum()),
                                     payload=sum(cost(q)*49152+int(q>0) for q in bits))
                save(records[tag],rows[tag])
            del items
        for tag,r in rows.items():
            save(root/f'dp_plan_{tag}.json',{i:v['bits'] for i,v in r.items()})
        print(layer,time.perf_counter()-start,flush=True)


if __name__=='__main__':
    run()
