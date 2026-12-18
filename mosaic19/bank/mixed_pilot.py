"""Locked B7m8 four-layer calibration pilot, board #5269. No dev or test."""
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
from . import dp
from .analyze import FP8
from .fit import initialize, evaluate
from .hybrid import calibrate, diagonal
from .run import digest

ROOT = Path('summaries')
LAYERS = (0, 3, 20, 37)
PLAN = 'b3555401b6b01f61c1b826e1a761cda4ddf457d667ed4e2b83cf55e4a2ab622e'
ARGS = dict(steps=128, batch=128, seed=1901, lr=.003)


def inputs(layer, ref):
    hashes = {}
    def read(name, path, indices):
        hashes[name] = digest(path)
        d = torch.load(path, map_location='cpu', weights_only=True)
        assert int(d['layer']) == layer
        docs = [str(d['doc'][i]) for i in indices]
        assert len(set(docs)) == 4 and docs == [v for v in docs[::256] for _ in range(256)]
        return docs[::256], tuple(d[k][list(indices)].cuda() for k in ('x','ids','p','y'))

    key = f'L{layer:02}'
    tech, t = read('tech', Path(f'data/{key}_train.pt'), range(1024))
    prose, p = read('prose', Path(f'data/prose/{key}_train.pt'), range(1024))
    assert tech == [str(i) for i in range(100000,100004)]
    assert prose == [str(i) for i in range(150000,150004)]
    for name,file in [("tech","teacher_all"),("prose","teacher_prose_train")]:
        receipts = json.loads((ROOT/(file+".json")).read_bytes())
        rec, = [r for r in receipts if r["layer"]==layer and r["split"]=="train"]
        assert rec["sha256"]==hashes[name]
    assert len(set(tech+prose)) == 8 and set(tech+prose).isdisjoint(ref['docs'])
    train = tuple(torch.cat(pair) for pair in zip(t,p))
    path = Path(f'data/domain/{key}_calibration.pt')
    cal = {}
    for j,(name,start) in enumerate([('technical',0),('books',2048)]):
        docs, cal[name] = read(name, path, range(start,start+1024))
        assert hashes[name] == ref['calibration_sha256']
        assert docs == ref['docs'][4*j:4*j+4]
    return train,cal,dict(sha=hashes,train=tech+prose,calibration=ref['docs'])


def fit_pair(b, centers, train, cal, args):
    raw = diagonal(b,centers,False)
    out = {}
    for label, mask in [('raw',None),('diagonal',raw['coef'].bool()),('shared',None)]:
        start = time.monotonic()
        model, history = (raw,[]) if label=='raw' else calibrate(b,train,**args,keep=mask)
        if train[0].is_cuda:
            torch.cuda.synchronize()
        stats = dict(seconds=time.monotonic()-start,history=history)
        for domain,sample in cal.items():
            doc = torch.arange(len(sample[0]),device=sample[0].device)//256
            stats[domain] = evaluate(model,sample,doc)
        out[label] = stats
    return model,out


def run(layer, bits, ref):
    from mosaic19.model19 import load_experts
    layout = dp.plan(bits)
    k = len(layout['centers'])
    assert bits == ref['bits'] and ref['n']==2048 and layout['weight_bytes']+k==ref['payload']
    train, cal, meta = inputs(layer,ref)
    w = dict(zip(('gate','up','down'), load_experts('model',layer,device='cuda')))
    centers = torch.tensor(layout['centers'],device='cuda')
    b,_ = initialize(w,train,k,2,centers)
    del w
    b['gain'] = torch.ones(k,512,device='cuda')
    state = dp.encode(b,layout)
    del b
    model, scores = fit_pair(dp.decode(state),centers,train,cal,ARGS)
    state.update(coef=model['coef'],gain=model['gain'])
    payload = {n:v.numel()*v.element_size() for n,v in state.items()}
    assert sum(payload.values()) == layout['weight_bytes']+k*2048+6144
    path = Path(f'runs/bank/L{layer:02}_B7m8.pt')
    tmp = path.with_suffix('.partial')
    torch.save({n:v.detach().cpu().contiguous().clone() for n,v in state.items()},tmp)
    size = tmp.stat().st_size
    assert sum(payload.values()) <= size <= FP8//3
    tmp.replace(path)
    return dict(layer=layer,inputs=meta,layout=layout,scores=scores,bytes=size,payload=payload,
                sha256=digest(path),path=path.as_posix(),ratio=FP8/size,
                trainable=dict(shared=512*k+512,diagonal=512*k+k))


def decision(rows):
    assert [r['layer'] for r in rows] == list(LAYERS)
    scores = {d:{m:math.prod(r['scores'][m][d]['moe_nmse'] for r in rows)**.25
                 for m in ('raw','diagonal','shared')} for d in ('technical','books')}
    ok = all(s['shared'] < min(s['raw'],s['diagonal']) for s in scores.values())
    return dict(geomean=scores,propose=ok and all(3*r['bytes'] <= FP8 for r in rows))


def main():
    plan = ROOT/'dp_plan_m8.json'
    assert digest(plan)==PLAN
    bits = json.loads(plan.read_bytes())
    refs = json.loads((ROOT/'dp_calibration_m8.json').read_bytes())
    report = ROOT/'b7m8_pilot.json'
    rows = []
    for layer in LAYERS:
        gc.collect()
        torch.cuda.empty_cache()
        if shutil.disk_usage('.').free < 14*2**30+FP8//3:
            raise RuntimeError('insufficient reserve')
        rows.append(run(layer,bits[str(layer)],refs[str(layer)]))
        result = dict(pid=os.getpid(),plan=PLAN,args=ARGS,rows=rows)
        if len(rows)==4:
            result.update(decision(rows))
        tmp = report.with_suffix('.partial')
        tmp.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
        tmp.replace(report)
        print(layer,rows[-1]['ratio'],result.get('geomean'),flush=True)


if __name__=='__main__':
    main()
