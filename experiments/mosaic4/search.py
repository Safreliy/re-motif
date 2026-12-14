"""Hard-map candidate search and source-only library growth."""
import torch
import graph
import library


def ridge(f,y,classes,reg=.1):
    """Standardize on fit set, fold feature normalization and bias into head."""
    m = f.mean(-2,keepdim=True)
    z = f-m
    scale = z.square().mean(-2,keepdim=True).clamp_min(1e-6).sqrt()
    z = z/scale
    t = torch.eye(classes,device=f.device,dtype=f.dtype)[y]
    gram = z.transpose(-2,-1)@z
    gram.diagonal(dim1=-2,dim2=-1).add_(reg*z.size(-2))
    w = torch.linalg.solve_ex(gram,z.transpose(-2,-1)@t)[0]/scale.transpose(-2,-1)
    return torch.cat((w,t.mean(-2,keepdim=True)-m@w),dim=-2)


def fixed_head(classes):
    h = torch.zeros(193,classes)
    for i in range(48//(2*classes)*2*classes):
        h[i:192:48,i%classes] = (1 if i//classes%2==0 else -1)/4
    return h


def assign(f,y,classes):
    # A port can be assigned only once. Greedy signed class-mean contrast.
    z = f.view(len(f),-1,4,48).mean(2)
    z = z-z.mean(1,keepdim=True)
    t = torch.eye(classes,device=f.device)[y]
    score = t.T@z / z.square().mean(1,keepdim=True).clamp_min(1e-6).sqrt()
    used = torch.zeros_like(z[:,0],dtype=torch.bool)
    indices = []
    for i in range(48):
        s = score[:,i%classes]*(1 if i//classes%2==0 else -1)
        ix = s.masked_fill(used,-torch.inf).argmax(1,keepdim=True)
        used.scatter_(1,ix,True)
        indices.append(ix)
    return torch.cat(indices,1)


def split(y,classes):
    counts = torch.bincount(y,minlength=classes).cpu().tolist()
    if min(counts)<2:
        raise ValueError('need at least two examples per class')
    labels = y.cpu().tolist()
    ranks = [0]*classes
    fit,hold = [],[]
    for i,c in enumerate(labels):
        (fit if ranks[c]<counts[c]*4//5 else hold).append(i)
        ranks[c] += 1
    return tuple(torch.tensor(i,device=y.device) for i in (fit,hold))


def features(lib,w,maps,x,batch=256):
    p = graph.Program(lib,maps).to(x.device)
    return torch.cat([p(chunk,w) for chunk in x.split(batch)],dim=1)


@torch.no_grad()
def adapt(lib,w,x,y,classes,seed,mode='free',candidates=32,*,discrete=False,
          batch=256,pack=8,reg=.1):
    fit,hold = split(y,classes)
    maps = [library.make_map(lib,seed*1009+i,mode) for i in range(candidates)]
    scores = []
    for i in range(0,candidates,pack):
        group = maps[i:i+pack]
        f = features(lib,w,group,x,batch)
        if discrete:
            head = fixed_head(classes).to(x.device)
            ix = assign(f[:,fit],y[fit],classes)
            for g,order in zip(group,ix.tolist()):
                g['out'] = [g['out'][j] for j in order]
            f = f.view(len(f),-1,4,48).gather(-1,ix[:,None,None,:].expand(-1,len(x),4,-1)).flatten(2)
        else:
            head = ridge(f[:,fit],y[fit],classes,reg)
        pred = graph.predict(f[:,hold],head)
        scores.append((pred.argmax(-1)==y[hold]).sum(1))
    correct = torch.cat(scores).tolist()
    winner = correct.index(max(correct))
    g = maps[winner]
    if not discrete:
        head = ridge(features(lib,w,[g],x,batch)[0],y,classes,reg)
    return g,head,dict(winner=winner,correct=correct,n=len(hold),discrete=discrete)



def _train(lib,w,maps,tasks,steps,batch,seed):
    """Train only source shared tables and temporary per-task linear classifiers."""
    dev = w.device
    p = graph.Program(lib,maps).to(dev)
    w = w.detach().clone().requires_grad_()
    c = int(max(t[1].max().item() for t in tasks))+1
    h = torch.zeros(len(tasks),192,c,device=dev,requires_grad=True)
    opt = torch.optim.AdamW([w,h],lr=.005)
    gen = torch.Generator(device=dev).manual_seed(seed)
    lengths = torch.tensor([len(t[0]) for t in tasks],device=dev)
    ix = (torch.rand(steps,len(tasks),batch,generator=gen,device=dev)*lengths[:,None]).long()
    ix += (lengths.cumsum(0)-lengths)[:,None]
    x,y = [torch.cat([t[i] for t in tasks]) for i in (0,1)]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        f = p(x[ix[step]],w)
        f = (f-f.mean(1,keepdim=True))*torch.rsqrt(f.var(1,unbiased=False,keepdim=True)+1e-5)
        loss = torch.nn.functional.cross_entropy((f@h).flatten(0,1),y[ix[step]].flatten())
        loss.backward()
        opt.step()
    return w.detach()


@torch.no_grad()
def _score(lib,w,maps,tasks,pack):
    """Same source fit subset and full source hold for every candidate."""
    fit,hold = [],[]
    for x,y,q,r in tasks:
        ix = torch.cat([(y==i).nonzero().flatten()[:32] for i in range(5)])
        fit.append((x[ix],y[ix]))
        hold.append((q,r))
    x,y = [torch.stack(items) for items in zip(*fit)]
    q,r = [torch.stack(items) for items in zip(*hold)]
    all_x = torch.cat((x,q),1).flatten(0,1)
    scores = []
    for start in range(0,len(maps),pack):
        f = features(lib,w,maps[start:start+pack],all_x)
        f = f.reshape(len(f),len(tasks),-1,192)
        h = ridge(f[:,:,:x.size(1)],y,5)
        pred = graph.predict(f[:,:,x.size(1):],h)
        scores.append((pred.argmax(-1)==r).float().mean(2))
    return torch.cat(scores).cpu().tolist()


def _cost(lib,g):
    # Structural proxy, not the serialized byte count reported by codec.
    bits = sum(8+8*len(src) for _,src in g['nodes']) + 8*len(g['out'])
    mac = sum(len(src)*graph.width(lib[k]) for k,src in graph.expand(lib,g)['nodes'])
    return bits,mac


def fit_source(tasks,seed,device,*,grow=True,steps=300,batch=64,population=16,
               mode='free',pack=8):
    if population<1 or population>128 or steps<3:
        raise ValueError('population or step budget')
    if grow and mode=='iii':
        raise ValueError('iii supports static only')
    lib,w = library.base(seed)
    w = w.to(device)
    maps = [library.make_map(lib,seed*1009+i,mode) for i in range(len(tasks))]
    history = []
    for phase in range(3):
        key = seed*100000+phase*1000+700
        w = _train(lib,w,maps,tasks,(phase+1)*steps//3-phase*steps//3,batch,key)
        if phase==2:
            break
        gen = phase+1
        # Compare incumbents and proposals on the same tasks. Rank donors on
        # their own source task, then mine closed paths from the best half.
        baseline = _score(lib,w,maps,tasks,pack)
        rank = sorted(range(len(tasks)),key=lambda i:-baseline[i][i])
        donors = rank[:max(1,len(tasks)//2)]
        if grow:
            proposals = library.propose(lib,[maps[i] for i in donors],gen,key,population,
                                        general=mode.removesuffix('_fixed')=='dag')
            for a in proposals:
                a['source_task'] = donors[a['source_task']]
        else:
            proposals = [dict(op='static') for _ in range(population)]
        pool = lib+[a['type'] for a in proposals] if grow else lib
        if mode.removesuffix('_fixed')=='dag':
            from graph_modes import make_map
            original = [make_map(lib,key+i,mode,source=True) for i in range(population)]
        else:
            original = [library.make_map(lib,key+i,mode) for i in range(population)]
        before = _score(lib,w,original,tasks,pack)
        candidates = []
        for i,a in enumerate(proposals):
            g = original[i]
            if grow:
                if mode.removesuffix('_fixed') in ('spatial','mesh','dag'):
                    from graph_modes import make_map
                    g = make_map(pool,key+i,mode,forced=len(lib)+i,source=True)
                else:
                    g = library.replace(lib,g,gen,len(lib)+i)
            else:
                # Same search budget: resample primitive IDs, retain graph.
                import random
                rng = random.Random(key+i+20000)
                nodes = []
                for k,src in g['nodes']:
                    ids = [j for j,t in enumerate(lib) if t['n']==len(src)
                           and graph.width(t)==graph.width(lib[k])]
                    nodes.append([rng.choice(ids),src])
                g = dict(g,nodes=nodes)
            candidates.append(g)
        acc = _score(pool,w,candidates,tasks,pack)
        for i,(g,a,scores) in enumerate(zip(candidates,proposals,acc)):
            bits,mac = _cost(pool,g)
            if grow:
                bits += _cost(lib,a['type'])[0]
            value = sum(scores)/len(scores)-1e-6*bits-1e-5*mac
            b0,m0 = _cost(lib,original[i])
            initial = sum(before[i])/len(tasks)
            delta = value-initial+1e-6*b0+1e-5*m0
            calls = sum(k==len(lib)+i for k,_ in g['nodes']) if grow else 0
            a.update(original=before[i],initial_bits=b0,initial_mac=m0,
                     delta=sum(scores)/len(scores)-initial,delta_penalized=delta,
                     placements=calls,scaffold_seed=key+i)
            a.update(index=i,score=value,acc=scores,bits_proxy=bits,mac_patch=mac,accepted=False)
        seen = set()
        winners = []
        for a in sorted(proposals,key=lambda p:-p['score']):
            signature = repr(a.get('type',a['index']))
            if signature in seen:
                continue
            seen.add(signature)
            if len(winners)<4:
                a['accepted'] = True
                if grow:
                    a['id'] = len(lib)
                    lib.append(a['type'])
                winners.append(a)
        history.append(dict(generation=gen,baseline=baseline,proposals=proposals,
                            distinct=len(seen),survivors=len(winners),
                            positive=sum(a['delta']>0 for a in proposals),
                            positive_penalized=sum(a['delta_penalized']>0 for a in proposals),
                            forced=not any(a['delta_penalized']>0 for a in winners)))
        maps = []
        for i in range(len(tasks)):
            a = winners[i%len(winners)]
            g = candidates[a['index']]
            if grow:
                old = len(pool)-population+a['index']
                g = dict(g,nodes=[[a['id'] if k==old else k,src] for k,src in g['nodes']])
            maps.append(g)
        history[-1]['training_usage'] = [[sum(k==a.get('id') for k,_ in g['nodes'])
                                           for g in maps] for a in winners]
    graph.validate(lib,w)
    return lib,w,history


def free_weights(lib,w,g,x,y,classes,seed,steps=100):
    """Break all tying in a selected hard map and adapt on support only."""
    import copy
    flat = graph.expand(lib,g)
    unique,rows = [],[]
    for node in flat['nodes']:
        t = copy.deepcopy(lib[node[0]])
        node[0] = len(unique)
        t['addr'],old = list(range(len(rows),len(rows)+len(t['addr']))),t['addr']
        rows.extend(old)
        unique.append(t)
    weights = _train(unique,w[rows],[flat],[(x,y)],steps,min(128,len(y)),seed)
    head = ridge(features(unique,weights,[flat],x)[0],y,classes)
    return unique,weights,flat,head,dict(steps=steps)

