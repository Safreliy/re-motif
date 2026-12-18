"""Separate cache, sequence length and prefix causality effects on a real document."""
import torch
from .storage import cache_bytes


def diagnose(m,tokens,emit):
    assert len(m.layers)==4 and tokens.size(1)>=129
    def collect(ids,lengths,cached):
        hidden = [[] for _ in m.layers]
        routes = [[] for _ in m.layers]
        hooks = []
        for i,layer in enumerate(m.layers):
            def store(module,args,out,i=i):
                hidden[i].append(out[0].detach().clone())
            def route(module,args,out,i=i):
                routes[i].append(args[1].detach().clone())
            hooks.append(layer.register_forward_hook(store))
            hooks.append(layer.mlp.experts.register_forward_hook(route))
        cache = None
        try:
            for segment in ids.split(lengths,dim=1):
                result = m(input_ids=segment,cache=cache,use_cache=cached)
                if cached:
                    cache = result.cache
        finally:
            for hook in hooks:
                hook.remove()
        if cached and len(lengths)>1:
            detail = []
            emit('cache_detail',chunks=lengths,storage=cache_bytes(cache,detail),cpu=detail,
                 seen=int(cache.get_seq_length()))
        return [(torch.cat(h).float(),torch.cat(r).sort(-1).values) for h,r in zip(hidden,routes)]

    def compare(tag,base,other,start,end):
        for i,((x,a),(y,b)) in enumerate(zip(base,other)):
            s = slice(start,end)
            err = (x[s]-y[s]).norm(dim=-1)/x[s].norm(dim=-1).clamp_min(1e-20)
            changed = (a[s]!=b[s]).any(-1)
            emit('compare',case=tag,layer=i,start=start,end=end,route_changes=int(changed.sum()),
                 rel_max=err.max().item(),rel_mean=err.mean().item(),argmax=int(err.argmax())+start,
                 rel_max_same_routes=err.masked_fill(changed,0).max().item())
    ids = tokens[:,:129]
    base = collect(ids,[129],False)
    compare('same_length',base,collect(ids,[129],True),0,129)
    changed = torch.cat((ids[:,:64],ids[:,64:].flip(1)),dim=1)
    compare('future_reversed',base,collect(changed,[129],False),0,64)
    for n in (32,64):
        short = collect(ids[:,:n],[n],False)
        compare('shorter',base,short,0,n)
        compare('short_same_length',short,collect(ids[:,:n],[n],True),0,n)
        chunks = [n]*(128//n)+[1]
        other = collect(ids,chunks,True)
        compare(f'chunk{n}',base,other,0,n)
        compare(f'chunk{n}',base,other,n,128)
        compare(f'chunk{n}',base,other,128,129)
