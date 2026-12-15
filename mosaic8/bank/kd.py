"""Distil fixed-index retrieval into addresses and/or shared donor output rows."""
import copy
import json
import random
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .bench import (base, datasets, dump, encode, evaluate, key, load_map,
                    ordered, parser, read, tokenize)
from .packed import pack, sha, storage


class Controller(nn.Module):
    """Training only. A hard address per replaced slot; shared updates indexed by donor."""
    def __init__(self, model, mapping, mode):
        super().__init__()
        bank = model.bank
        device = bank.wo.device
        old = torch.tensor(mapping['routes'])
        used, compact = old.unique(sorted=True, return_inverse=True)
        if not torch.equal(compact.view_as(old), bank.addresses.cpu().long()):
            raise ValueError('map and bank differ')
        to_compact = torch.full((old.numel(),),-1)
        to_compact[used] = torch.arange(len(used))
        self.selected = torch.tensor(mapping['selected'])
        self.donors = torch.tensor(mapping['candidates'])
        if not torch.equal(old.flatten()[self.selected],self.donors[:,0]):
            raise ValueError('first candidate must be initial assignment')
        choices = to_compact[self.donors]
        if choices.min()<0:
            raise ValueError('every candidate must be retained')
        changed = choices.unique(sorted=True)
        to_delta = torch.full((len(used),),-1)
        to_delta[changed] = torch.arange(len(changed))
        self.changed = changed.to(device)
        self.original_ids = used[changed]
        self.routes = old
        scores = torch.zeros_like(choices,dtype=torch.float,device=device)
        scores[:,0] = 0.12
        self.logits = nn.Parameter(scores, requires_grad=mode in ('address','joint'))
        self.delta = None
        if mode in ('bank','joint'):
            self.delta = nn.Parameter(torch.zeros((len(changed),*bank.wo.shape[1:]),device=device))
        self.layout = []
        G = old.size(1)
        for i, layer in enumerate(model.encoder.layer):
            rows = (self.selected//G==i).nonzero().flatten()
            keep = torch.ones(G,dtype=torch.bool)
            keep[self.selected[rows]%G] = False
            fixed = to_compact[old[i,keep]]
            calls = torch.cat((fixed, choices[rows].flatten()))
            tuned = (to_delta[calls]>=0).nonzero().flatten()
            self.layout.append((rows.to(device),len(fixed),calls.to(device),
                                tuned.to(device),to_delta[calls[tuned]].to(device)))
            def make_forward(target, index):
                # apply_chunking_to_forward checks signature size including defaults.
                def forward(x):
                    return self.forward_layer(x, bank, target, index)
                return forward
            layer.feed_forward_chunk = make_forward(layer, i)

    def forward_layer(self,x,b,l,i):
        rows,n,idx,tuned,delta_ids = self.layout[i]
        wi = b.wi.index_select(0,idx).flatten(0,1)
        bi = b.bi.index_select(0,idx).flatten()
        h = l.intermediate.intermediate_act_fn(F.linear(x,wi,bi))
        wo = b.wo.index_select(0,idx)
        if self.delta is not None:
            corr = self.delta.index_select(0,delta_ids).to(wo.dtype)
            wo = wo.index_add(0,tuned,corr)
        soft = self.logits.index_select(0,rows).softmax(-1)
        hard = torch.zeros_like(soft).scatter_(1,soft.argmax(1,keepdim=True),1.)
        gates = torch.cat((soft.new_ones(n), (hard + (soft-soft.detach())).flatten()))
        h = h.unflatten(-1,(len(idx),-1))*gates.to(h.dtype)[:,None]
        y = F.linear(h.flatten(-2), wo.flatten(0,1).T,l.output.dense.bias)
        return l.output.LayerNorm(y+x)

    def routes_now(self):
        rows = self.donors.gather(1,self.logits.detach().argmax(1).cpu()[:,None])
        routes = self.routes.clone()
        routes.flatten()[self.selected] = rows.flatten()
        return routes

    @torch.no_grad()
    def freeze(self, model):
        """Compile into unchanged graph and discard soft alternative calls."""
        b = model.bank
        routes = self.routes_now()
        if self.delta is not None:
            b.wo.index_add_(0,self.changed,self.delta.to(b.wo.dtype))
        for l in model.encoder.layer:
            del l.feed_forward_chunk
        used, inverse = routes.unique(sorted=True,return_inverse=True)
        assert torch.equal(used, self.routes.unique(sorted=True))
        b.addresses.copy_(inverse.view_as(routes))
        return routes


def fit(model, mapping, batches, args, mode):
    ctrl = Controller(model,mapping,mode)
    groups = []
    if ctrl.logits.requires_grad:
        groups.append(dict(params=[ctrl.logits],lr=args.lr_addr))
    if ctrl.delta is not None:
        groups.append(dict(params=[ctrl.delta],lr=args.lr_bank))
    opt = torch.optim.AdamW(groups,weight_decay=0)
    trace = []
    for step,(batch,z0,docs) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        z = encode(model,batch)
        def score(v):
            return ((docs @ v.unsqueeze(-1)).squeeze(-1)/args.temp)
        kl = F.kl_div(score(z).log_softmax(1),score(z0).softmax(1),reduction='batchmean')
        mse = (z-z0).square().sum(1).mean()
        loss = mse + args.kl*kl
        (loss*64).backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 64, error_if_nonfinite=True)
        opt.step()
        if step%10==0 or step+1==len(batches):
            row = dict(step=step+1,mse=float(mse.detach()),kl=float(kl.detach()),
                       changed=int((ctrl.routes_now()!=ctrl.routes).sum()))
            trace.append(row)
            print(mode,row,flush=True)
    routes = ctrl.freeze(model)
    return routes, ctrl.changed, trace


@torch.no_grad()
def teacher_batches(args, model, tok, data):
    """Reuse identical train queries, positive-page passages and teacher hard lists."""
    rng = random.Random(args.seed)
    rows,indices = {},{}
    n = args.train_bs
    for domain in args.domains:
        docs,_,D,*_ = data[domain]
        train = read(args.data/domain/'train.jsonl')
        positives = {p for r in train for p in r['pos']}
        passages = [r for r in docs if r['page'] in positives]
        if not passages:
            raise ValueError('no train positive documents')
        rows[domain] = train,passages
        indices[domain] = torch.as_tensor(D,device='cuda')
    batches,history = [],[]
    for step in range(args.steps):
        domain = args.domains[step%len(args.domains)]
        train,passages = rows[domain]
        docs_step = (step//len(args.domains))%3==2
        selected = rng.choices(passages if docs_step else train,k=n)
        batch = tokenize(tok,[r['text'] for r in selected],128 if docs_step else 96)
        z0 = encode(model,batch)
        index = indices[domain]
        # Ignore the passage itself as a trivial near-one similarity.
        scores = z0 @ index.T
        if docs_step:
            scores.masked_fill_(scores>.99,-torch.inf)
        ids = scores.topk(min(args.neg,len(index)),dim=1).indices
        batches.append((batch,z0,index[ids]))
        history.append(dict(domain=domain,passage=docs_step,ids=[r['id'] for r in selected]))
    return batches,history


def main():
    p = parser()
    p.add_argument('--steps',type=int,default=60)
    p.add_argument('--train-bs',type=int,default=16)
    p.add_argument('--neg',type=int,default=48)
    p.add_argument('--temp',type=float,default=.03)
    p.add_argument('--kl',type=float,default=.25)
    p.add_argument('--lr-addr',type=float,default=.04)
    p.add_argument('--lr-bank',type=float,default=.00008)
    p.add_argument('--modes',nargs='+',default=['address','bank','joint'],choices=['address','bank','joint'])
    p.add_argument('--top',type=int,default=2)
    args = p.parse_args()
    if args.split!='dev':
        p.error('train/dev only')
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    root = args.out
    dest = root/f'kd{args.seed}'
    model,tok = base(args)
    data = dict(datasets(args,tok))
    batches,history = teacher_batches(args,model,tok,data)
    dump(dest/'fit.json',dict(history=history,config={k:str(v) for k,v in vars(args).items()}))
    chosen = [args.variant] if args.variant else json.loads((root/'selected.json').read_text())[:args.top]
    results = {}
    for name in chosen:
        mapping = load_map(root,name)
        prepared = ordered(copy.deepcopy(model),root,mapping)
        pack(prepared,mapping['routes'])
        for mode in args.modes:
            begin = time.perf_counter()
            variant = f'{name}_{mode}'
            m = copy.deepcopy(prepared)
            routes,changed,trace = fit(m,mapping,batches,args,mode)
            output = dict(mapping, routes=routes.tolist(), origin=name, training=mode)
            if mode!='address':
                path = dest/f'{variant}.pt'
                torch.save(dict(indices=changed.cpu(),wo=m.bank.wo[changed].cpu()),path)
                output['update'] = dict(file=path.name,sha256=sha(path),bytes=path.stat().st_size)
            dump(dest/'maps'/f'{variant}.json',output)
            metrics = evaluate(m,data,dest/'ranks',variant)
            results[variant] = dict(metrics=metrics,storage=storage(m),trace=trace,
                                    seconds=time.perf_counter()-begin,elapsed=time.perf_counter()-start)
            dump(dest/'results.json',results)
            del m
        del prepared
    ranked = sorted(results,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(dest/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
