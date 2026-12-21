"""Dev-only paired local training."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from .bank import initialize, link
from .compact import compact, foreign


def probe(bank,x,y,prior=None,counts=None):
    # Prefer a pair with substantial foreign coefficient.
    e,s = bank.idx.shape
    score = bank.coeff.abs()
    if counts is not None:
        source = bank.owners[bank.idx] if hasattr(bank,'owners') else bank.idx//(len(bank.gate)//e)
        score = score*torch.minimum(counts[:,None],counts[source])
    loc = int(score.masked_fill(~foreign(bank),-1.).argmax())
    user = loc//s
    block = int(bank.idx[user,loc%s])
    owner = int(bank.owners[block]) if hasattr(bank,'owners') else block//(len(bank.gate)//e)
    if prior:
        block = prior['block']
        owner,user = prior['experts']
    parts = []
    for i in (owner,user):
        ids = torch.full((len(x),1),i,device=x.device)
        err = bank.experts(x,ids)[:,0]-y[:,i]
        loss = err.square().sum()/y[:,i].square().sum().clamp_min(1e-16)
        parts.append([a[block].clone() for a in torch.autograd.grad(loss,(bank.gate,bank.up,bank.down))])
    return dict(block=block,experts=[owner,user],**{key:[float(a.norm()),float(b.norm()),float(torch.cosine_similarity(a.flatten(),b.flatten(),0))]
            for key,a,b in zip(('gate','up','down'),*parts)})


def stats(bank,batch,freq,coeff=None,taps=None):
    x,ids,p,y = batch
    with torch.autocast(x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
        out = bank.experts(x,ids,coeff)
    if taps is not None:
        taps.append((out,ids))
    err = out-y.float()
    mix = (err*p[...,None]).sum(1)
    target = (y.float()*p[...,None]).sum(1)
    return torch.stack([(err.square().sum(-1)*freq[ids]).sum(),(y.float().square().sum(-1)*freq[ids]).sum(),
                        mix.square().sum(),target.square().sum()])


@torch.no_grad()
def validate(bank,data,bs,coeff=None):
    freq = bank.coeff.new_ones(bank.idx.size(0))
    totals = sum(stats(bank,[v[i:i+bs] for v in data],freq,coeff)
                 for i in range(0,len(data[0]),bs))
    return (totals[::2]/totals[1::2].clamp_min(1e-16)).tolist()


def fit(a,teacher,tr,dv,base=None,zero=None):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    device = tr[0].device
    n = len(tr[0])
    x = tr[0][torch.randperm(n,device=device)[:256]]
    bank,common = initialize(teacher,x,a.width,a.own,a.cross,a.random)
    e = len(bank.idx)
    home = a.own//a.width
    bias = None
    if getattr(a,'offset',0):
        from .offset import offsets
        assert a.offset>0 and base is not None
        bias = offsets(tr,e,a.offset)
        if getattr(a,'nobias',False):
            bias.zero_()
    if base is not None:
        from .hybrid import regress
        regress(bank,x,common,base,a.random,bias)
    link_target = common if bias is None else common-bias.float()
    if a.blocks:
        assert a.width==a.own and not a.link
        priority = None
        if getattr(a,'gain',False):
            from mosaic20.controls.owner import scores
            priority = scores(bank,tr,bias)
        bank = compact(bank,tr,x,link_target,a.blocks,a.cross+1,a.private,priority,zero if getattr(a,"specialize",False) else None)
    if a.link:
        link(bank,x,link_target,home,a.cap)
    del link_target
    if bias is not None:
        bank.register_buffer('bias',bias)
    if getattr(a,'topology',None):
        from .topology import vary
        vary(bank,a.topology,a.seed+131)
    external = foreign(bank)
    blocked = external if a.private else None
    if getattr(a,'skip_only',False):
        blocked = ~zero[:,None]
    if blocked is not None:
        with torch.no_grad():
            bank.coeff.masked_fill_(blocked,0.)
    if a.rank:
        bank.left = torch.nn.Parameter(torch.randn(e,a.rank,x.shape[1],device=device)*.02)
        bank.right = torch.nn.Parameter(torch.zeros_like(bank.left))
    initial = {k:v.clone() for k,v in bank.state_dict().items() if k not in ('idx','owners')}
    result = dict(args=vars(a),train=n,dev=len(dv[0]),history=[])
    if a.blocks:
        result['owners'] = bank.owners.tolist()
        if priority is not None:
            result['train_gain'] = priority.tolist()
    if a.cross and not a.frozen and not a.private and not getattr(a,'owner_only',False):
        count = tr[1].flatten().bincount(minlength=e)
        info = probe(bank,x[:32],common[:32],counts=count)
        info['train_count'] = count[info['experts']].tolist()
        info['dev_count'] = dv[1].flatten().bincount(minlength=e)[info['experts']].tolist()
        result['grad_norm_norm_cos'] = info
    mats = [p.requires_grad_(not a.frozen) for p in (bank.gate,bank.up,bank.down)]
    if a.rank:
        mats += [bank.left,bank.right]
    opt = torch.optim.AdamW([dict(params=mats,lr=a.lr),dict(params=[bank.coeff],lr=.01)],
                            weight_decay=0,fused=device.type=='cuda')
    freq = torch.bincount(tr[1].flatten(),minlength=e).float().clamp_min(1).pow(-a.balance)
    best = float('inf')
    stale = 0
    conflict = torch.zeros(3,device=device)
    partition = torch.Generator(device=device).manual_seed(a.seed+31)
    for step in range(a.steps+1):
        if step%a.interval==0 or step==a.steps:
            scores = validate(bank,dv,a.batch)
            metric = sum(scores)
            if not metric < float('inf'):
                raise ValueError(scores)
            record = dict(step=step,expert_mix=scores,seconds=time.monotonic()-start)
            print(json.dumps(record),flush=True)
            result['history'].append(record)
            if metric < best:
                stale = 0 if metric < best*.999 else stale+1
                best = metric
                saved = bank.packed()
                result['best_step'] = step
            else:
                stale += 1
            if stale>=a.patience or step==a.steps:
                break
        if getattr(a,'rewire',0) and step and step%a.rewire==0 and not a.private:
            from .rewire import update
            assert not a.blocks and a.cross>0
            change = update(bank,tr,freq,opt,a.cap,result.get('grad_norm_norm_cos'))
            result.setdefault('rewire',[]).append(dict(step=step,**change))
        r = torch.randint(n,(a.batch,),device=device)
        opt.zero_grad(set_to_none=True)
        taps = []
        batch = [v[r] for v in tr]
        s = stats(bank,batch,freq,taps=taps)
        loss = (s[::2]/s[1::2].clamp_min(1e-16)).sum()
        if a.common:
            if a.stream:
                from .bank import stream_targets
                cx = tr[0][torch.randint(n,(a.stream,),device=device)]
                ids,y = stream_targets(teacher,base,cx,step)
            else:
                r = torch.randint(len(x),(32,),device=device)
                ids = torch.randint(e,(len(r),8),device=device)
                y = common[r[:,None],ids]
                cx = x[r]
            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                pred = bank.experts(cx,ids)
            taps.append((pred,ids))
            loss = loss+a.common*(pred-y).square().sum()/y.square().sum().clamp_min(1e-16)
        if getattr(a,'owner_only',False):
            from .conflict import owner_only
            assert not a.frozen and not a.rewire and not a.private and not a.project
            owner_only(loss,taps,[batch[0],cx] if a.common else [batch[0]],bank,external)
        elif a.project and not a.frozen:
            from .conflict import backward
            side = torch.randperm(e,generator=partition,device=device)<e//2
            conflict += backward(loss,taps,mats[:3],side)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(mats,1.)
        opt.step()
        if blocked is not None:
            with torch.no_grad():
                bank.coeff.masked_fill_(blocked,0.)
    bank.load_state_dict(saved)
    result['conflict_live_negative_sumcos'] = conflict.tolist()
    from .audit import edges
    if 'grad_norm_norm_cos' in result:
        before = result['grad_norm_norm_cos']
        result['grad_after'] = probe(bank,x[:32],common[:32],before)
        j = before['block']
        result['probe_drift'] = {k:float((saved[k][j].float()-initial[k][j]).norm()/initial[k][j].norm().clamp_min(1e-20))
                                 for k in ('gate','up','down')}
    result['edge_stats'] = edges(bank,dv)
    result['packed'] = validate(bank,dv,a.batch)
    result['train_packed'] = validate(bank,tr,a.batch)
    no = bank.coeff.detach().clone()
    no[external] = 0
    result['no_cross'] = validate(bank,dv,a.batch,no)
    perm = bank.coeff.detach().clone()
    if a.blocks:
        perm[external] = perm[external].roll(1,0)
    else:
        perm[:,home:] = perm[:,home:].roll(1,0)
    result['perm_coeff'] = validate(bank,dv,a.batch,perm)
    if bias is not None:
        assert not a.rank
        result['offset_only'] = validate(bank,dv,a.batch,torch.zeros_like(no))
        bank.bias.zero_()
        result['no_offset'] = validate(bank,dv,a.batch)
        bank.load_state_dict(saved)
    if a.rank:
        bank.right.data.zero_()
        result['no_delta'] = validate(bank,dv,a.batch)
        bank.load_state_dict(saved)
    result['relative_change_packed'] = {k:float((v.float()-initial[k]).norm()/initial[k].norm().clamp_min(1.)) for k,v in saved.items() if k not in ('idx','owners')}
    counts = torch.bincount(tr[1].flatten(),minlength=e)
    live = (bank.coeff.abs()>.01)&(counts[:,None]>0)
    degree = torch.bincount(bank.idx[live],minlength=len(bank.gate))
    result['degree_hist'] = torch.bincount(degree).tolist()
    result['assigned_hist'] = torch.bincount(torch.bincount(bank.idx.flatten(),minlength=len(bank.gate))).tolist()
    result['traffic_shared_fraction'] = float((counts[:,None]*live*(degree[bank.idx]>=2)).sum()/(counts[:,None]*live).sum())
    result.update(shared_fraction=float((degree>=2).float().mean()),live=int(live.sum()),
                  payload=sum(v.nbytes for v in saved.values()),seconds=time.monotonic()-start,
                  peak=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
    return result,saved


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    for key,val in dict(model=r'E:\MosaicXIX\model',data='data',tag='pilot',seed=2001,layer=0,
                        batch=256,steps=500,interval=50,patience=5,width=16,own=80,cross=3,
                        lr=.0001,common=.2,balance=.5,rank=0,cap=0,budget=0,stream=0,blocks=0,rewire=0,offset=0.).items():
        parser.add_argument('--'+key,default=val,type=type(val))
    for key in ('random','frozen','save','link','project','signal','private'):
        parser.add_argument('--'+key,action='store_true')
    parser.add_argument('--base',choices=['dp4','dp6'],default='dp6')
    return parser.parse_args(argv)


def combine(result,saved,meta):
    saved['bits'] = meta['bits']
    result['bits_sha256'] = hashlib.sha256(bytes(meta['bits'])).hexdigest()
    result['hybrid'] = meta
    assert result['payload']==meta['reserve']
    result['total_bytes'] = meta['base_bytes']+result['payload']
    for key in ('packed','no_cross','perm_coeff','no_delta','offset_only','no_offset'):
        if key in result:
            result['combined_'+key] = [v*w for v,w in zip(result[key],meta['base_nmse'])]


def main():
    from mosaic19.model19 import load_experts
    a = arguments()
    torch.set_num_threads(1)
    def read(split):
        path = Path(a.data)/f'L{a.layer:02}_{split}.pt'
        obj = torch.load(path,map_location='cpu',weights_only=True)
        return [obj[k].cuda() for k in ('x','ids','p','y')],set(obj['doc'])
    tr,t = read('train')
    dv,d = read('dev')
    assert t.isdisjoint(d)
    teacher = load_experts(a.model,a.layer)
    base = None
    if a.budget:
        from .hybrid import prepare
        start = time.monotonic()
        tr,dv,base,meta = prepare(a,teacher,tr,dv)
        meta['prepare_s'] = time.monotonic()-start
    result,saved = fit(a,teacher,tr,dv,base)
    if base is not None:
        combine(result,saved,meta)

        if a.signal:
            from .signal import signal,stratify
            meta['dev_structure'] = signal(tr,dv)
            meta['dev_diagonal'] = stratify(dv,meta['bits'])
    for split in ('train','dev'):
        with (Path(a.data)/f'L{a.layer:02}_{split}.pt').open('rb') as f:
            result[split+'_sha'] = hashlib.file_digest(f,'sha256').hexdigest()
    if a.save:
        path = Path('runs')/f'a_{a.tag}.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save(saved,path)
        result.update(file_size=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path = Path('summaries')/f'a_{a.tag}.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='edge_stats'}),flush=True)


if __name__=='__main__':
    main()
