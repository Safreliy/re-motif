"""Build packed experts from small real BF16 chunks, without full-layer expansion."""
import torch
from torch import nn

from .packed import Experts, Packed


def allocate(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


def destination(sample, count, upgrades):
    m = allocate(Packed)
    m.bits, m.embed = sample.bits, False
    for name in ('data','scale'):
        tensor = getattr(sample,name)
        m.register_buffer(name,tensor.new_empty(count,*tensor.shape[1:]))
    if upgrades:
        m.register_buffer('extra',sample.data.new_empty(upgrades,*sample.data.shape[1:-1],16))
    return m


def stream_experts(chunks, count, bits, device, selected=None):
    selected = sorted(selected or [])
    if selected and (bits!=2 or len(set(selected))!=len(selected) or selected[0]<0 or selected[-1]>=count):
        raise ValueError('Invalid upgrades')
    result = allocate(Experts)
    rank = None
    if selected:
        rank = torch.full((count,),-1,dtype=torch.int16,device=device)
        rank[selected] = torch.arange(len(selected),dtype=torch.int16,device=device)
    result.register_buffer('rank',rank)
    start = high = 0
    for gu,d in chunks:
        end = start+len(gu)
        assert start<end<=count and len(gu)==len(d)
        local = [i-start for i in selected if start<=i<end]
        part = Experts(gu,d,bits,device,local or None)
        for name in ('gu','down'):
            src = getattr(part,name)
            if not start:
                setattr(result,name,destination(src,count,len(selected)))
            dst = getattr(result,name)
            dst.data[start:end].copy_(src.data)
            dst.scale[start:end].copy_(src.scale)
            if local:
                dst.extra[high:high+len(local)].copy_(src.extra)
        start = end
        high += len(local)
        del part
    assert start==count and high==len(selected)
    return result


def real_chunks(root,prefix,device,batch=8):
    from ..model19 import Store,dequant
    with Store(root) as store:
        for start in range(0,256,batch):
            n = min(batch,256-start)
            gu = torch.empty(n,1024,2048,dtype=torch.bfloat16,device=device)
            d = torch.empty(n,2048,512,dtype=torch.bfloat16,device=device)
            g,u = gu.chunk(2,1)
            for name,buf in (('gate',g),('up',u),('down',d)):
                for j in range(n):
                    key = f'{prefix}mlp.experts.{start+j}.{name}_proj.weight'
                    w = store.get(key).to(device)
                    scale = store.get(key+'_scale_inv').to(device)
                    if w.shape!=buf[j].shape:
                        raise ValueError(key)
                    buf[j].copy_(dequant(w,scale))
            if not (torch.isfinite(gu).all() and torch.isfinite(d).all()):
                raise ValueError(f'Nonfinite weights in {prefix} starting at {start}')
            yield gu,d


def skeleton(t,i):
    from ..model19 import BASE
    from ..model19.teacher import hf
    prefix = f'{BASE}layers.{i}.'
    with torch.device('meta'):
        layer = hf.Qwen4MoeTextDecoderLayer(t.config,i)
    layer.mlp.experts = nn.Identity()
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = nn.Identity()
    t._fill(layer,prefix,{})
    return layer,prefix


def streamed_layer(t,i,bits,selected):
    layer,prefix = skeleton(t,i)
    chunks = real_chunks(t.root,prefix,t.device)
    layer.mlp.experts = stream_experts(chunks,256,bits,t.device,selected)
    return layer
