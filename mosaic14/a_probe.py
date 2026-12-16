"""Read-only residual diagnostics on dev for final hier_both and a_layer_norm."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model import Config, Model
from train import evaluate, loss


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def depth(model, root, b, t, device, amp):
    """One full window per article, capped at b, same window for both models."""
    offsets = np.fromfile(root / 'dev.idx',dtype='<i8')
    data = np.fromfile(root / 'dev.bin',dtype='<u2')
    doc_ids = np.flatnonzero(np.diff(offsets)>t)[:b].tolist()
    if not doc_ids:
        raise ValueError('no full dev windows')
    windows = np.stack([data[offsets[i]:offsets[i]+t+1] for i in doc_ids])
    tokens = torch.as_tensor(windows.astype(np.int64),device=device)
    residuals, calls = [], []

    def capture_residual(_, args, out):
        out.retain_grad()
        residuals.append(out)

    def capture_stage(_, args, out):
        out.retain_grad()
        calls.append((args[0],out))

    hooks = [layer.register_forward_hook(capture_residual) for layer in model.layers]
    hooks.append(model.ffn.bank.register_forward_hook(capture_stage))
    mode = model.training
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        value = loss(model,tokens[:,:-1],tokens[:,1:],amp)
        value.backward()

        def rms(x):
            return x.detach().float().square().mean().sqrt()

        if len(calls)!=2*len(model.layers) or len(residuals)!=len(model.layers):
            raise ValueError('unexpected call graph')
        stats = []
        names = ['residual','x','a','inner','b','grad_residual','grad_a','grad_b','mean_energy_fraction']
        for i,r in enumerate(residuals):
            (x,a),(inner,out) = calls[2*i:2*i+2]
            u = (x+a).detach().float()
            fraction = u.mean(-1).square().mean()/u.square().mean().clamp_min(1e-20)
            stats.append(torch.stack([rms(z) for z in (r,x,a,inner,out,r.grad,a.grad,out.grad)] + [fraction]))
        rows = [dict(zip(names,row)) for row in torch.stack(stats).cpu().tolist()]
        return dict(doc_ids=doc_ids,n_tokens=t*len(doc_ids),nll=value.item(),layers=rows,
                    grad_ratio=rows[0]['grad_residual']/rows[-1]['grad_residual'])
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        model.train(mode)


def run(ckpt, data, device='cuda'):
    state = torch.load(ckpt,map_location='cpu',weights_only=True)
    c = state['config']
    cfg = Config(**dict(c['model'], seed=c['seed']))
    if (state['step']!=c['steps'] or c.get('wall_s') or state['data_sha256']!=digest(data/'data.json')
            or cfg.kind!='hier' or not cfg.stage_skip or cfg.stage_scale!='dense'
            or cfg.stage_gain!=1 or cfg.learn_gain or cfg.stage_norm not in ('rms','layer')
            or cfg.motif_routes is not None):
        raise ValueError('expected final hier_both or a_layer_norm checkpoint on matching data')
    model = Model(cfg)
    expected = model.ffn.routes.clone()
    model.load_state_dict(state['model'])
    if not torch.equal(model.ffn.routes,expected):
        raise ValueError('unexpected routes')
    model.to(device)
    b,t = c['batch'],c.get('seq',cfg.seq)
    amp = c.get('bf16',device.startswith('cuda'))
    measurements = depth(model,data,b,t,device,amp)
    other = 'layer' if cfg.stage_norm=='rms' else 'rms'
    rows = {}
    for name,norm,skip in [('original',cfg.stage_norm,True),('swap_norm',other,True),
                           ('remove_skip',cfg.stage_norm,False)]:
        model.ffn.stage_norm = norm
        model.ffn.stage_skip = skip
        rows[name] = evaluate(model,data,'dev',b,t,device,amp)
    return dict(version=1,split='dev',config=c,checkpoint_sha256=digest(ckpt),
                data_sha256=state['data_sha256'],depth=measurements,rows=rows)


def campaign(root, data, device='cuda', seeds=(101,113,127,139,151,163)):
    results = {}
    for seed in seeds:
        for name,norm in [('hier_both','rms'),('a_layer_norm','layer')]:
            key = f'{name}_{seed}'
            result = run(root/key/'last.pt',data,device)
            cfg = result['config']
            if cfg['seed']!=seed or cfg['model'].get('stage_norm','rms')!=norm:
                raise ValueError(key)
            results[key] = result
            print(key,{k:r['ppl'] for k,r in result['rows'].items()},flush=True)
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = campaign(a.root,a.data,a.device)
    text = json.dumps(result,allow_nan=False,indent=2)
    with a.out.open('x',encoding='utf8') as f:
        f.write(text+'\n')
