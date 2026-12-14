"""One post-confirmation exploration on validation only. Reuse axialA for the baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time

import torch

from .motif_macro import Macro, pairs_from_source
from .train import atomic, batch, diagnose, fit, map_seed, nmse


def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def evaluate(root, seed, method, pairs, source, bank, meta, data):
    seeds = [map_seed(seed,p['program_id'],16,4) for p in meta]
    x,y,xq,yq = data
    model = Macro(bank.clone(),pairs,seeds).cuda().float()
    init = model.indices().tolist()
    assert [name for name,_ in model.named_parameters()]==['logits']
    stats = fit(model,x,y,200)
    layers = diagnose(model,x,y)
    cost = model.cost()
    assert cost['map_bits']==128 and cost['bank_bits']==2176
    name = f'raw/macro/{method}_{seed}.json'
    cfg = dict(run_id='macro',phase='val',geometry='B',address='macro',k=16,W=16,L=4,
               layout_seed=0,bank_seed=seed,scale=1.,source=source,method=method,**cost)
    with torch.no_grad():
        pred = model(xq,selection='hard')
        hard = nmse(pred,yq).tolist()
        soft = nmse(model(xq,tau=.25,selection='soft'),yq).tolist()
        train = nmse(model(x,selection='hard'),y).tolist()
        odd = (pred+model(-xq,selection='hard')).abs().max().item()
        ids = model.indices()
        assert torch.equal(model.bank.cpu().reshape_as(bank),bank)
        assert torch.equal(model.pairs.cpu().reshape_as(pairs),pairs)
        rows = [dict(**cfg,**p,map_seed=seeds[i],task=i,batch_tasks=len(meta),
                     shots=32,queries=512,updates=200,checkpoint=name,diagnostic=name,
                     model=None,nmse=hard[i],soft_nmse=soft[i],train_nmse=train[i],
                     seconds=stats['seconds'],peak_bytes=stats['peak_bytes'])
                for i,p in enumerate(meta)]
        atomic(root/name,dict(**cfg,**stats,initial_indices=init,indices=ids.tolist(),
               expanded=model.expand_indices(ids).tolist(),pairs=pairs.tolist(),bank=bank.tolist(),
               odd_residual=odd,layers=layers,map_seeds=seeds,programs=[p['program_id'] for p in meta]))
        print(seed,method,statistics.mean(hard),stats['seconds'],flush=True)
    return rows,init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol_commit')
    ap.add_argument('--root',type=Path,default=Path('docs/mosaic2'))
    args = ap.parse_args()
    assert re.fullmatch('[0-9a-f]{7,40}',args.protocol_commit)
    root = args.root
    out = root/'raw/macro'
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    print('PID',os.getpid(),flush=True)
    baseline = root/'raw/axialA/metrics.jsonl'
    sources = [f'checkpoints/axialA/s{seed:03}.json' for seed in [0,1]]
    files = [Path(__file__).with_name(f'{n}.py') for n in
             ['run_macro','motif_macro','graph','train','tasks']]
    atomic(out/'manifest.json',dict(pid=os.getpid(),started=time.time(),protocol=args.protocol_commit,
           torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
           sha256={f.name:digest(f) for f in [*files,baseline,*(root/s for s in sources)]}))
    rows = list(map(json.loads,baseline.read_text().splitlines()))
    assert len(rows)==32 and all(r['phase']=='val' and r['method']=='transfer' for r in rows)
    meta,arrays = batch('val',16)
    data = [a.cuda() for a in arrays]
    for seed,source in enumerate(sources):
        ck = json.loads((root/source).read_text())
        assert ck['phase']=='source' and ck['bank_seed']==seed and ck['scale']==1
        bank = torch.tensor(ck['bank'])
        indices = torch.tensor(ck['indices'])
        assert bank.shape==(1,16,4) and indices.shape==(32,60)
        starts = []
        for method,random_seed in [('frequent',None),('random',81000+seed)]:
            pairs = pairs_from_source(indices,random_seed=random_seed)
            result,init = evaluate(root,seed,method,pairs,source,bank,meta,data)
            rows.extend(result)
            starts.append(init)
            atomic(out/'macro.jsonl',rows,lines=True)
        assert starts[0]==starts[1]
    assert len(rows)==96
    atomic(out/'complete.json',dict(pid=os.getpid(),ended=time.time(),rows=len(rows)))
    print('DONE',flush=True)


if __name__=='__main__':
    main()
