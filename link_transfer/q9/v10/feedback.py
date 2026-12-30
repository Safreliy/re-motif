"""Q9 fit document split. Input from q8.panel(root, 'fit')."""
import random


def positions(cfg, data):
    _, y, doc = data
    n = cfg["batch"] * cfg["steps"]
    length = cfg["length"]
    if n < 0 or not 1 <= length <= 512:
        raise ValueError("train schedule")
    def ids(mask):
        return mask.nonzero().flatten().tolist()

    full = y[:, -1] != -100
    group = doc % 11
    inner = ids(group == 6)
    calibration = ids((group == 5) & full)
    pool = ids(full & (group != 5) & (group != 6) & (group != 7))
    confirm = ids((group == 7) & (doc >= 51))
    if len(inner) < 32 or len(calibration) < 2 or not pool or not confirm:
        raise ValueError("empty fit partition")
    rng = random.Random(cfg["seed"])
    rng.shuffle(calibration)
    train = []
    while len(train) < n:
        rng.shuffle(pool)
        train.extend((i, rng.randint(0, 512-length)) for i in pool[:n-len(train)])
    return dict(inner=inner[:32], inner_full=inner, calibration=calibration[:2],
                train=train, confirm=confirm)


def marginal(target, mixed, candidate, down):
    """Single replacement SSE gain for each row, including cross-terms."""
    residual = (mixed-target) @ down.T
    delta = candidate-mixed
    return (-2*((residual @ down)*delta).sum(0)
            - down.square().sum(0)*delta.square().sum(0))


def gains(weights, x, codec):
    """Price private two-projection rows at initialization on fit calibration."""
    import torch.nn.functional as F
    import q8
    import mechanism

    g,u,d = weights
    x = x.reshape(-1,g.shape[1]).float()
    plan = q8.fit(g,u,d,x,tune=True)
    strong = plan.allocate(196608,'mixed',8)
    target = plan.target
    del plan
    def product(g,u):
        return F.silu(x @ g.float().T)*(x @ u.float().T)
    mixed = product(strong.gate.decode(), strong.up.decode())
    v = x[:256].square().mean(0)
    importance = v/v.mean().clamp_min(1e-12)+.01
    def proposal(w,j):
        if codec == 'vq_both':
            bank,idx,c = mechanism.vector_init(w,j,importance)
            return mechanism.synthesize(bank,idx,c,w.shape[1])
        import mechanism9
        bank,idx,c = mechanism9.initial(w,j,importance,codec)
        return mechanism9.synthesize(bank,idx,c,w.shape[1])
    vq = product(proposal(g,0),proposal(u,1))
    # A fixed codec has identical price for every position. Count actual
    # index widths and tables in the stream ledger, independent of ranking.
    price = {"vq_both":368.5,"vq_mid":192.5,"vq_low":52.5}[codec]
    energy = (target @ d.float().T).square().sum().clamp_min(1e-20)
    return marginal(target,mixed,vq,d.float()) / (energy*price)


def allocate(pairs, weights, xs, cfg):
    import torch
    policy, rows = cfg['placement'], cfg['rows']
    if policy not in ('fixed','marked','random','gain','global','global_random',
                      'reverse','tail','window','global_window'):
        raise ValueError('unknown placement')
    layers = sorted(pairs)
    if rows < 32 or rows%32 or not layers:
        raise ValueError('row budget must use 32-row blocks')
    radius = min(rows-32,128) if policy.startswith('global') else 0
    counts = {i:rows-radius for i in layers}
    order, blocks = {}, []
    for i in layers:
        ids = (~pairs[i].mask.any(0)).nonzero().flatten()
        if len(ids)<rows+radius:
            raise ValueError('insufficient unpromoted rows')
        if policy in ('random','global_random'):
            rng = random.Random(cfg['seed']*1009+i)
            scores = torch.tensor([rng.random() for _ in range(len(ids))],device=ids.device)
        elif policy in ('gain','global','reverse','window','global_window'):
            with torch.no_grad():
                scores = gains(weights[i],xs[i],cfg['codec'])[ids]
            if not scores.isfinite().all():
                raise ValueError('nonfinite calibration gain')
            if policy=='reverse':
                scores = -scores
            if policy.endswith('window'):
                # Score runs in eligible order, useful when nearby clients
                # benefit from staying together despite a changed owner.
                width = rows-radius
                start = int(scores.unfold(0,rows+radius,1).sum(1).argmax())
                segment = slice(start,start+rows+radius)
                order[i] = ids[segment]
                if radius:
                    extra = scores[segment][width:].reshape(-1,32).sum(1)
                    blocks.extend((v,i,j) for j,v in enumerate(extra.tolist()))
                continue
        else:
            order[i] = ids.flip(0) if policy=='tail' else ids
            continue
        rank = scores.argsort(descending=True,stable=True)
        order[i] = ids[rank]
        if radius:
            extra = scores[rank[rows-radius:rows+radius]].reshape(-1,32).sum(1)
            blocks.extend((v,i,j) for j,v in enumerate(extra.tolist()))
    # Prefix-constrained knapsack over contiguous segments. For ordinary
    # sorted rows the cheaper greedy allocation is exact.
    limit=len(layers)*radius//32
    if policy=='global_window' and radius:
        dp={0:(0.,())}
        for i in layers:
            cumulative=[0.]
            for gain,layer,_ in blocks:
                if layer==i:
                    cumulative.append(cumulative[-1]+gain)
            updated={}
            for spent,(value,chosen) in dp.items():
                for j,gain in enumerate(cumulative[:limit-spent+1]):
                    key=spent+j
                    option=(value+gain,chosen+(j,))
                    if key not in updated or option>updated[key]:
                        updated[key]=option
            dp=updated
        for i,j in zip(layers,dp[limit][1]):
            counts[i]+=32*j
    else:
        for _,i,_ in sorted(blocks,key=lambda b:(-b[0],b[1],b[2]))[:limit]:
            counts[i]+=32
    if sum(counts.values()) != rows*len(layers):
        raise ValueError('global budget')
    return {i:order[i][:counts[i]].sort().values for i in layers}
