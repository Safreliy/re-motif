"""Coalesce duplicate local non-linear calls; compare compact storage and executed shapes."""
from unittest.mock import patch
import time

import torch
from torch import nn
import numpy as np

from .bench import (assemble, base, datasets, dump, encode, evaluate, parser, read,
                    tokenize)
from .packed import storage


def linear(weight,bias):
    m = nn.Linear(weight.shape[1],weight.shape[0],bias=bias is not None,
                  dtype=weight.dtype,device='meta')
    m.weight = nn.Parameter(weight.contiguous(),requires_grad=False)
    if bias is not None:
        m.bias = nn.Parameter(bias,requires_grad=False)
    return m.eval()


@torch.no_grad()
def fuse(model):
    """One invocation per (recipient layer, compact donor id). Cross-layer reuse becomes copies."""
    b = model.bank
    for i,l in enumerate(model.encoder.layer):
        ids, inverse = torch.unique(b.addresses[i].long(),sorted=True,return_inverse=True)
        # Tiny CPU sum avoids non-deterministic CUDA scatter while compiling.
        gains = torch.ones(len(inverse)) if b.gains is None else b.gains[i].cpu().float()
        total = torch.zeros(len(ids)).index_add_(0,inverse.cpu(),gains)
        wi = b.wi.index_select(0,ids).flatten(0,1)
        bi = b.bi.index_select(0,ids).flatten()
        wo = b.wo.index_select(0,ids)*total.to(b.wo)[:,None,None]
        l.intermediate.dense = linear(wi,bi)
        l.output.dense = linear(wo.flatten(0,1).T,l.output.dense.bias.detach())
    del model.bank
    return model.eval()


@torch.inference_mode()
def bench(model,batch,args,graph):
    """Only encoder, CLS and L2 on already resident tensors. Synchronized wall time."""
    run = lambda: encode(model,batch)
    for _ in range(args.warm):
        run()
    if graph:
        from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
        # The HF SDPA mask helper reads torch.all(mask == 1) on the host.
        # For this fixed input decide the all-ones branch before capture.
        all_ones = bool(batch['attention_mask'].bool().all())
        def expand(mask,dtype,tgt_len=None):
            if all_ones:
                return None
            return _prepare_4d_attention_mask(mask,dtype,tgt_len)
        expected = run()
        g = torch.cuda.CUDAGraph()
        with patch('transformers.models.xlm_roberta.modeling_xlm_roberta._prepare_4d_attention_mask_for_sdpa',expand):
            with torch.cuda.graph(g):
                y = run()
        run = g.replay
        run()
        torch.testing.assert_close(y,expected,atol=1e-6,rtol=0.)
        for _ in range(args.warm):
            run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.time()
    latencies = []
    for _ in range(args.iterations):
        t = time.perf_counter()
        run()
        torch.cuda.synchronize()
        latencies.append((time.perf_counter()-t)*1000)
    n = batch['input_ids'].shape[0]
    t = time.perf_counter()
    for _ in range(args.iterations):
        run()
    torch.cuda.synchronize()
    sec = time.perf_counter()-t
    return dict(graph=graph,shape=list(batch['input_ids'].shape),begin=begin,end=time.time(),
                warm=args.warm,iters=args.iterations,peak_allocated=torch.cuda.max_memory_allocated(),
                p50_ms=float(np.median(latencies)),p95_ms=float(np.percentile(latencies,95)),
                throughput=n*args.iterations/sec,latency_ms=latencies)


def measure(m,batches,args):
    result = dict(weights=sum(t.nbytes for t in m.state_dict().values()))
    if hasattr(m,'bank'):
        result['bank'] = storage(m)
    else:
        result['widths'] = [l.intermediate.dense.out_features for l in m.encoder.layer]
    for use_graph in ([False,True] if args.graphs else [False]):
        for batch in batches:
            stats = bench(m,batch,args,use_graph)
            result['graph%d_b%d'%(use_graph,len(batch['input_ids']))] = stats
            print({k:v for k,v in stats.items() if k!='latency_ms'},flush=True)
    return result


def main():
    p = parser()
    p.add_argument('--warm',type=int,default=16)
    p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--graphs',action='store_true')
    p.set_defaults(source='kd808',variant='contiguous_intra_5_bank',bundle='fused_kd')
    args = p.parse_args()
    if args.split!='dev':
        p.error('dev only')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    root = args.out
    out = root/args.bundle
    m,tok = base(args)
    rows = [r for d in args.domains for r in read(args.data/d/'dev.jsonl')[:16]]
    # Batch 1 and 32 have the same padded length and include the same first query.
    batch = tokenize(tok,[r['text'] for r in rows])
    batches = [{k:v[:1] for k,v in batch.items()},batch]
    manifest = dict(ids=[r['id'] for r in rows],source=args.source,variant=args.variant)
    manifest['base'] = measure(m,batches,args)
    assemble(m,root,root/args.source,args.variant)
    manifest['gather'] = measure(m,batches,args)
    z = encode(m,batch)
    start = time.perf_counter()
    fuse(m)
    torch.cuda.synchronize()
    manifest['compile_seconds'] = time.perf_counter()-start
    manifest['max_delta'] = float((encode(m,batch)-z).abs().max())
    manifest['fused'] = measure(m,batches,args)
    manifest['metrics'] = evaluate(m,dict(datasets(args,tok)),out/'ranks',args.variant)
    dump(out/'benchmark.json',manifest)


if __name__=='__main__':
    main()
