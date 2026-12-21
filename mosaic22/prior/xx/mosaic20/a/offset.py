"""Static expert output offsets, fit to the train mixture without input features."""
import torch


@torch.no_grad()
def offsets(data,e,ratio):
    _,ids,p,delta = data
    cov = delta.new_zeros(e,e,dtype=torch.float)
    rhs = delta.new_zeros(e,delta.size(-1),dtype=torch.float)
    for ii,pp,yy in zip(ids.split(512),p.split(512),delta.split(512)):
        q = cov.new_zeros(len(ii),e).scatter(1,ii,pp.float())
        cov.addmm_(q.T,q)
        rhs.addmm_(q.T,(pp[...,None]*yy.float()).sum(1))
    cov.diagonal().add_(ratio*cov.diagonal().mean().clamp_min(1e-16))
    return torch.linalg.solve(cov,rhs).bfloat16()


class Offset(torch.nn.Module):
    def __init__(self,bias):
        super().__init__()
        self.register_buffer('bias',bias)

    def forward(self,x,ids,p):
        return (self.bias[ids].float()*p[...,None]).sum(1)


@torch.no_grad()
def full_control(a,teacher,tr,dv,losses,runs,summary,ts,ds,stem):
    """Give all remaining bytes after BF16 offsets back to the DP solver."""
    from .hybrid import prepare
    from .scale import digest
    import json,hashlib
    opts = type(a)(**vars(a))
    opts.own = opts.cross = opts.rank = opts.blocks = 0
    rt,rd,_,meta = prepare(opts,teacher,tr,dv,losses)
    bias = offsets(rt,len(teacher[0]),a.offset)
    size = meta['base_bytes']+bias.nbytes
    assert bias.nbytes==meta['reserve'] and size<=a.budget
    x,ids,p,y = rd
    err = y-bias[ids].float()
    def energy(r):
        return torch.stack([r.square().sum(),(p[...,None]*r).sum(1).square().sum()])
    measured = (energy(err)/energy(y)*y.new_tensor(meta['base_nmse'])).tolist()
    name = f'a_{stem}_offset_L{a.layer:02}'
    artifact = runs/(name+'.pt')
    temp = artifact.with_suffix('.tmp')
    torch.save(dict(bias=bias,bits=meta['bits']),temp)
    temp.replace(artifact)
    result = dict(train_sha=ts,dev_sha=ds,bits_sha256=hashlib.sha256(bytes(meta['bits'])).hexdigest(),
                  sha256=digest(artifact),file_size=artifact.stat().st_size,resident_bytes=size,
                  offset=a.offset,layer=a.layer,budget=a.budget,hybrid=meta,combined_packed=measured)
    record = summary/(name+'.json')
    temp = record.with_suffix('.tmp')
    temp.write_text(json.dumps(result,allow_nan=False))
    temp.replace(record)
    print(name,measured,flush=True)
