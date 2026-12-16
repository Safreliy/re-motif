"""Paired steady-state BF16 generation timings on fixed dev tokens."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, Model


def cache_for(model, batch):
    c = model.cfg
    return model.embed.weight.new_empty(c.layers,2,batch,c.heads,c.seq,c.d//c.heads)


def cached(model, ids, kv, offset=0):
    """Causal prompt or a single new token. Return only final-position logits."""
    b, t = ids.shape
    end = offset+t
    assert (offset == 0 or t == 1) and end <= model.cfg.seq
    x = model.embed(ids)
    cos, sin = model.cos[offset:end], model.sin[offset:end]

    def rotate(z):
        a, b = z.chunk(2,-1)
        return z*cos + torch.cat((-b,a),-1)*sin

    for i, layer in enumerate(model.layers):
        q,k,v = layer.qkv(layer.norm1(x)).view(b,t,3,layer.heads,-1).transpose(1,3).unbind(2)
        keys, values = kv[i].unbind()
        keys[:,:,offset:end].copy_(rotate(k))
        values[:,:,offset:end].copy_(v)
        y = F.scaled_dot_product_attention(rotate(q), keys[:,:,:end], values[:,:,:end],
                                           is_causal=offset == 0)
        x = x + layer.out(y.transpose(1,2).reshape_as(x))
        x = x + model.ffn(layer.norm2(x),i)
    return F.linear(model.norm(x[:,-1]),model.embed.weight)


def load_run(path, device):
    ckpt = torch.load(path/"last.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = Model(Config(**dict(cfg["model"],seed=cfg["seed"])))
    model.load_state_dict(ckpt["model"])
    return model.eval().to(device=device,dtype=torch.bfloat16 if device=="cuda" else torch.float32)


@torch.inference_mode()
def benchmark(args):
    models = [load_run(p,args.device) for p in args.runs]
    sync = torch.cuda.synchronize if args.device=="cuda" else lambda: None
    n, m, batch = args.prompt,args.decode,args.batch
    data = np.fromfile(args.data/"dev.bin",dtype="<u2",count=batch*(n+m))
    tokens = torch.as_tensor(data.astype(np.int64),device=args.device).view(batch,n+m)
    cache = [cache_for(model,batch) for model in models]
    prompt = tokens[:,:n]
    decode = list(tokens[:,n:].split(1,dim=1))
    errors = []
    for model, kv in zip(models, cache):
        assert n+m <= model.cfg.seq
        ref = model(tokens).float()
        first = cached(model,prompt,kv)
        for j, x in enumerate(decode):
            last = cached(model,x,kv,n+j)
        target = ref[:,[n-1,-1]]
        diff = torch.stack((first,last),1).float()-target
        rel = (diff.norm()/target.norm().clamp_min(1e-8)).item()
        if not rel < .05:
            raise ValueError(f"KV relative discrepancy {rel}")
        errors.append(rel)
    with args.out.open("x",encoding="utf8") as f:
        for r in range(-args.warmup,args.rounds):
            order = list(range(len(models)))
            if r%2:
                order.reverse()
            for pos,i in enumerate(order):
                model, kv = models[i], cache[i]
                sync()
                t0 = time.perf_counter()
                for _ in range(args.repeat):
                    cached(model,prompt,kv)
                sync()
                t1 = time.perf_counter()
                for j,x in enumerate(decode):
                    cached(model,x,kv,n+j)
                sync()
                t2 = time.perf_counter()
                if r >= 0:
                    row = dict(run=args.runs[i].name,round=r,position=pos,batch=batch,prompt=n,
                               decode=m,warmup=args.warmup,repeat=args.repeat,device=args.device,
                               dtype=str(kv.dtype),kv_bytes=kv.nbytes,kv_relative_error=errors[i],
                               prefill_s=(t1-t0)/args.repeat,decode_s=t2-t1,
                               prefill_tokens_s=n*batch*args.repeat/(t1-t0),decode_tokens_s=m*batch/(t2-t1))
                    print(json.dumps(row),file=f,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs",nargs="+",required=True,type=Path)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    for key, default in dict(batch=1,prompt=128,decode=32,repeat=8,warmup=2,rounds=10).items():
        p.add_argument("--"+key,type=int,default=default)
    benchmark(p.parse_args())
