"""Compute a DP6 plan from calibration only. Separate --check reads dev."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import torch
from . import predict,quant_budget
from .adaptive import load
from .allocate import allocate,cost
from .packed import load_dp
from .packed_dp import STEPS


def save(path,rows):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def plan_layer(layer,data):
    from mosaic19.model19 import load_experts
    (x,ids,p,y),docs,sha = load(data/f'L{layer:02}_calibration.pt')
    assert len(x)==1024 and set(map(str,docs))==set(map(str,range(200000,200004)))
    weights = load_experts('model',layer,device='cuda')
    num = sum(w.numel() for w in weights)
    losses = {}
    def collect(q,out):
        err = (out.float()-y.float()).square().sum(-1)*p.float().square()
        losses[q] = torch.zeros(256,dtype=torch.float64).scatter_add_(
            0,ids.flatten().cpu(),err.flatten().cpu().double())
    collect(0,torch.zeros_like(y))
    for q,steps in STEPS.items():
        ws,_ = quant_budget(weights,num*q//8+2*num//128,128,steps)
        collect(q,predict(ws,x,ids))
        del ws
    bits = allocate(losses,5440)
    skipped = torch.tensor(bits)[ids.cpu()]==0
    return dict(bits=bits,counts=dict(Counter(bits)),calibration_sha256=sha,
                docs=sorted(set(map(str,docs))),n=len(x),dropped=int(skipped.sum()),
                payload=sum(cost(q)*49152+int(q>0) for q in bits))


def check_layer(layer,data,plan):
    key = str(layer)
    bits = json.loads(plan.read_text())[key]
    path = Path(f'summaries/controls_L{layer:02}_allocate_pilot_dev.jsonl')
    row, = [r for r in map(json.loads,path.read_text().splitlines()) if r['method']=='dp6']
    assert bits==row['bits']
    (x,ids,p,y),docs,sha = load(data/f'L{layer:02}_dev.pt')
    assert sha==row['sha256'] and len(x)==row['n']
    model = load_dp('model',layer,plan=plan)
    nbytes = sum(t.nbytes for t in model.buffers())
    assert nbytes==row['bytes']-bits.count(0)
    ref = (y.float()*p.unsqueeze(-1)).sum(1)
    z = model(x,ids,p)
    nmse = float((z.float()-ref).square().sum()/ref.square().sum())
    first = float((model(x[:1],ids[:1],p[:1]).float()-z[:1]).norm()/z[:1].float().norm())
    delta = nmse-row['moe_nmse']
    assert abs(delta)<.001 and first<.01,(delta,first)
    return dict(dev_sha256=sha,calibration_sha256=row['calibration_sha256'],n=len(x),
                packed_nmse=nmse,control_nmse=row['moe_nmse'],delta=delta,decode_rel=first,
                payload=nbytes,ratio=805502976/nbytes,dropped=row['dropped_assignments'])


@torch.inference_mode()
def main(layers,data,check):
    torch.set_num_threads(1)
    plan = Path('summaries/dp_plan.json')
    record = Path('summaries/dp_check.json' if check else 'summaries/dp_calibration.json')
    rows = json.loads(record.read_text()) if record.exists() else {}
    for layer in layers:
        key = str(layer)
        if not check and key in rows:
            import hashlib
            with (data/f'L{layer:02}_calibration.pt').open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()==rows[key]['calibration_sha256']:
                    save(plan,{i:r['bits'] for i,r in rows.items()})
                    print(layer,'resumed',flush=True)
                    continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        entry = check_layer(layer,data,plan) if check else plan_layer(layer,data)
        torch.cuda.synchronize()
        rows[key] = dict(entry,seconds=time.perf_counter()-t,
                         peak_allocated=torch.cuda.max_memory_allocated(),
                         peak_reserved=torch.cuda.max_memory_reserved())
        save(record,rows)
        if not check:
            save(plan,{i:r['bits'] for i,r in rows.items()})
        print(layer,{k:v for k,v in rows[key].items() if k!='bits'},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers',nargs='+',type=int,default=list(range(40)))
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--check',action='store_true')
    main(**vars(parser.parse_args()))
