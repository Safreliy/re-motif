"""Fixed DP6 budget on m8 calibration, retaining every expert at >=2 bits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import torch
from . import predict,quant_budget
from .allocate import allocate,cost
from .adaptive import load
from .domain import SETS,STEPS,digest,loss,subset,save
from .packed import load_dp

ROOT = Path('summaries')
PILOT = (0,3,20,37)
PLAN = ROOT/'dp_plan_m8q2.json'
META = ROOT/'dp_calibration_m8q2.json'


def constrained(losses,limit=5440):
    # An all-q2 solution is feasible. Any solution using even one zero
    # costs more in loss, including when all the true losses vanish.
    assert len(losses[2])*cost(2)<=limit
    assert all((v>=0).all() for v in losses.values())
    penalty = 2*float(losses[2].double().sum())+1
    bits = allocate({**losses,0:torch.full_like(losses[2],penalty,dtype=torch.float64)},limit)
    assert min(bits)>=2 and sum(map(cost,bits))<=limit
    return bits


def fit(i,ref):
    from mosaic19.model19 import load_experts
    a = Path(f'data/domain/L{i:02}_calibration.pt')
    b = Path(f'data/L{i:02}_calibration.pt')
    assert digest(a)==ref['calibration_sha256'] and digest(b)==ref['original_sha256']
    data,base = (torch.load(p,map_location='cpu',weights_only=True) for p in (a,b))
    assert data['layer']==base['layer']==i and SETS['m8']==ref['docs']
    selected,sha = subset(data,base,SETS['m8'])
    assert sha==ref['subset_sha256'] and ref['n']==2048
    x,ids,p,y = (v.cuda() for v in selected)
    del data,base,selected
    ws = load_experts('model',i,device='cuda')
    num = sum(w.numel() for w in ws)
    losses = {0:loss(torch.zeros_like(y),y,p,ids)}
    for q,steps in STEPS.items():
        qw,_ = quant_budget(ws,num*q//8+2*num//128,128,steps)
        losses[q] = loss(predict(qw,x,ids),y,p,ids)
        del qw
    assert allocate(losses,5440)==ref['bits']
    bits = constrained(losses)
    payload = sum(cost(q)*49152+1 for q in bits)
    assert payload<=267387136 and payload*3<=805502976
    return dict(ref,bits=bits,counts=dict(Counter(bits)),payload=payload,dropped=0)


def check(i):
    (x,ids,p,y),docs,sha = load(Path(f'data/L{i:02}_dev.pt'))
    assert len(x)==1024 and set(map(str,docs))==set(map(str,range(300000,300004)))
    teacher = (y.float()*p.float().unsqueeze(-1)).sum(1)
    result = dict(sha256=sha,n=len(x))
    for name in ('m8','m8q2'):
        path = ROOT/f'dp_plan_{name}.json'
        bits = json.loads(path.read_bytes())[str(i)]
        z = load_dp('model',i,plan=path)
        payload = sum(t.nbytes for t in z.buffers())
        assert payload==sum(cost(q)*49152+int(q>0) for q in bits)
        out = z(x,ids,p).float()
        err = (out-teacher).square().sum(-1).double()
        energy = teacher.square().sum(-1).double()
        pairs = {}
        for doc in sorted(set(docs)):
            mask = torch.tensor([d==doc for d in docs],device=x.device)
            pairs[str(doc)] = [float(err[mask].sum()),float(energy[mask].sum())]
        dropped = torch.tensor(bits,device=x.device)[ids]==0
        weights = p.float().square()*y.float().square().sum(-1)
        result[name] = dict(payload=payload,moe_nmse=float(err.sum()/energy.sum()),docs=pairs,
                            missed=int(dropped.sum()),missed_energy_share=float(weights[dropped].sum()/weights.sum()))
        del z
    return result


@torch.inference_mode()
def run(all_layers):
    torch.set_num_threads(1)
    baseline = json.loads((ROOT/'dp_calibration_m8.json').read_bytes())
    ordinary = json.loads((ROOT/'dp_plan_m8.json').read_bytes())
    rows = json.loads(META.read_bytes()) if META.exists() else {}
    checks = ROOT/'dp_check_m8q2.json'
    if all_layers:
        assert checks.exists() and set(json.loads(checks.read_bytes()))==set(map(str,PILOT))
    for i in (range(40) if all_layers else PILOT):
        key = str(i)
        ref = baseline[key]
        assert ordinary[key]==ref['bits']
        if key not in rows or rows[key]['subset_sha256']!=ref['subset_sha256']:
            rows[key] = fit(i,ref)
            save(META,rows)
        save(PLAN,{k:v['bits'] for k,v in rows.items()})
        print(i,rows[key]['payload'],rows[key]['counts'],flush=True)
    if not all_layers:
        results = {str(i):check(i) for i in PILOT}
        save(checks,results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--all',action='store_true')
    run(parser.parse_args().all)
