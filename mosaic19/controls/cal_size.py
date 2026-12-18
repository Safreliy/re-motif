"""Compare archived 4- and 17-document DP6 allocations on identical dev17."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import torch

from . import metrics, predict, quant
from .adaptive import load
from .allocate import cost
from .compare import compare
from .packed_dp import STEPS

ROOT = Path('summaries')


def retained_weights(weights,bits):
    result = [torch.zeros_like(w) for w in weights]
    for q,n in STEPS.items():
        ids = [i for i,b in enumerate(bits) if b==q]
        for j in range(0,len(ids),8):
            sub = ids[j:j+8]
            for z,w in zip(result,weights):
                z[sub] = quant(w[sub],q,128,n)
    return result


def omissions(bits,ids,p,ref,docs):
    omit = torch.tensor(bits,device=ids.device)[ids]==0
    energy = ref.float().square().sum(-1).double()*p.double().square()
    details = {}
    for key in sorted(set(docs)):
        mask = torch.tensor([d==key for d in docs],device=ids.device)
        cur,eng = omit[mask],energy[mask]
        details[str(key)] = [int(cur.sum()),cur.numel(),float(eng[cur].sum()),float(eng.sum())]
    totals = list(map(sum,zip(*details.values())))
    return dict(missed=totals[0],routes=totals[1],fraction=totals[0]/totals[1],
                missed_energy=totals[2],energy=totals[3],energy_fraction=totals[2]/totals[3],
                by_document=details)


def read_plan(layer,n):
    suffix = '_pilot' if n==4 else ''
    path = ROOT/f'controls_L{layer:02}_allocate{suffix}_dev.jsonl'
    row, = [r for r in map(json.loads,path.read_text(encoding='utf8').splitlines())
            if r['method']=='dp6']
    assert row['calibration_n']==256*n and row['layer']==layer
    assert len(row['bits'])==256 and sum(map(cost,row['bits']))<=5440
    return row


@torch.inference_mode()
def run():
    from mosaic19.model19 import load_experts
    results,plans,metadata = {},{},{}
    for layer in [0,3,20]:
        key = str(layer)
        pilot,full = read_plan(layer,4),read_plan(layer,17)
        bits = full['bits']
        path = Path(f'data/full/L{layer:02}_calibration.pt')
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==full['calibration_sha256']
        cal = torch.load(path,map_location='cpu',weights_only=True)
        assert len(cal['ids'])==4352
        assert set(map(str,cal['doc']))==set(map(str,range(200000,200017)))
        plans[key] = bits
        metadata[key] = dict(bits=bits,counts=dict(Counter(bits)),calibration_sha256=full['calibration_sha256'],
                             docs=sorted(set(map(str,cal['doc']))),n=len(cal['ids']),
                             dropped=int((torch.tensor(bits)[cal['ids']]==0).sum()),
                             payload=full['bytes']-bits.count(0))
        del cal
        (x,ids,p,y),docs,sha = load(Path(f'data/full/L{layer:02}_dev.pt'))
        assert sha==full['sha256'] and len(x)==4352
        assert set(map(str,docs))==set(map(str,range(300000,300017)))
        weights = load_experts('model',layer,device='cuda')
        pred = predict(retained_weights(weights,pilot['bits']),x,ids)
        del weights
        check = dict(layer=layer,n=len(x),split='dev',sha256=sha,method='cal4',
                     **metrics(pred,y,p,docs,ids))
        del pred
        entry = dict(comparison=compare(dict(full,method='cal17'),check),dev_sha256=sha,
                     changed=sum(a!=b for a,b in zip(pilot['bits'],bits)))
        for n,source,r in [(4,pilot,check),(17,full,full)]:
            drop = omissions(source['bits'],ids,p,y,docs)
            if n==17:
                assert drop['missed']==full['dropped_assignments']
            entry[f'cal{n}'] = dict(calibration_sha256=source['calibration_sha256'],
                                    expert_nmse=r['expert_nmse'],moe_nmse=r['moe_nmse'],
                                    packed_bytes=source['bytes']-source['bits'].count(0),
                                    docs=r['docs'],**drop)
            print(layer,n,r['moe_nmse'],drop['missed'],drop['energy_fraction'],flush=True)
        results[key] = entry
    for name,data in [('dp_plan17',plans),('dp_calibration17',metadata),('dp_cal_size',results)]:
        (ROOT/f'{name}.json').write_text(json.dumps(data,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    run()
