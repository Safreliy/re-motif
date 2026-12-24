"""Single-batch replay without optimizer steps. No changes to production code."""
import argparse
import os
import subprocess
import sys
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from mosaic26.b import train
from mosaic26.b.model import LM
from .control import Control,fingerprint


def fingerprint_buffer(x):
    import hashlib
    return hashlib.sha256(bytes(x.cpu().flatten().tolist())).hexdigest()


def stats(first,second):
    x,y = first.float(),second.float()
    assert x.isfinite().all() and y.isfinite().all()
    return dict(n=x.numel(),changed=int((x!=y).sum()),max_abs=float((x-y).abs().max()),
                rel_norm=float((x-y).norm()/x.norm().clamp_min(1e-30)))


def repeat(fn):
    x = fn()
    return [stats(x,fn()) for _ in range(3)]


def run(root,device):
    cuda = device=='cuda'
    length,batch,d,layers = (256,32,512,10) if cuda else (64,2,64,2)
    x,sha = train.read(root,'train',device)
    torch.manual_seed(25)
    cfg = dict(kind='spec',d=d,layers=layers,length=length,halves=True,
               depth=2,scale=38,link='sum',transfer=False,reuse=True)
    def rng():
        return [fingerprint_buffer(torch.get_rng_state()),
                fingerprint_buffer(torch.cuda.get_rng_state()) if cuda else None]
    def init(cls):
        torch.manual_seed(25)
        initial = rng()
        m = cls(**cfg)
        key = fingerprint(m)
        if cls is Control:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(25)
                assert key==fingerprint(LM(**cfg))
        return m.to(device),dict(before=initial,after=rng(),state=key)
    m,meta = init(LM)
    control,alt = init(Control)
    assert meta==alt
    assert all(torch.equal(v,control.state_dict()[k]) for k,v in m.state_dict().items())
    assert not getattr(control,'blocked',False)
    assert not any(b.ff.spec.mask.any() for b in m.blocks)
    ids = torch.randperm((len(x)-1)//length,generator=torch.Generator().manual_seed(2500))[:batch]
    xy = x[ids.to(device)[:,None]*length+torch.arange(length+1,device=device)].long()
    check = torch.randperm((len(x)-1)//length,generator=torch.Generator().manual_seed(2500))[:batch]
    xy2 = x.unfold(0,length+1,length)[check.to(device)].long()
    assert torch.equal(xy,xy2) and xy.stride()==xy2.stride()
    data_sha = fingerprint_buffer(xy)
    assert not cuda or sha=='b9beb9664dc7789e51849d8e2a7a015228ee55a7f341c3eeb7829181ebe54b26'
    b = m.blocks[-1]
    cache = {}
    def record(key):
        def hook(module,args,out):
            cache[key] = out
        return hook
    def inputs(key):
        def hook(module,args):
            cache[key] = args[0]
        return hook
    handles = [b.ff.router.register_forward_hook(record('scores')),
               b.ff.up.register_forward_hook(record('up')),
               b.ff.down.register_forward_pre_hook(inputs('mixed')),
               b.qkv.register_forward_hook(record('qkv')),
               b.out.register_forward_pre_hook(inputs('attn'))]
    routes = []
    def route_hook(module,args,out):
        routes.append(out.detach().float().topk(2).indices)
    handles.extend(layer.ff.router.register_forward_hook(route_hook) for layer in m.blocks)
    before = rng()
    with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
        logits,aux = m(xy[:,:-1])
        loss = F.cross_entropy(logits.flatten(0,1),xy[:,1:].reshape(-1))
    loss = loss+.01*aux
    for h in handles:
        h.remove()
    names,params = zip(*m.named_parameters())
    original = torch.autograd.grad(loss,params,retain_graph=True)
    for layer in m.blocks:
        layer.ff.spec.probe.grad = None
    again = torch.autograd.grad(loss,params,retain_graph=True)
    full = {k:stats(v,w) for k,v,w in zip(names,original,again) if not torch.equal(v,w)}
    del again
    for layer in m.blocks:
        layer.ff.spec.probe.grad = None
    gm,ga = torch.autograd.grad(loss,(cache['mixed'],cache['attn']))
    with torch.no_grad():
        vals,ids = cache['scores'].float().topk(2)
        bank = b.ff.bank(F.silu(cache['up'])).float()
        grad_mix = gm[...,:b.ff.shared].reshape_as(bank).float()
        upstream = (grad_mix*bank).sum(-1).unsqueeze(-2)*vals.softmax(-1).unsqueeze(-1)
        recipe = b.ff.spec(b.ff.recipe).detach()
        qkv = cache['qkv'].detach()
    recipe.requires_grad_(True)
    gathered = recipe[ids]
    def gather_grad():
        return torch.autograd.grad(gathered,recipe,upstream,retain_graph=True)[0]
    qkv.requires_grad_(True)
    q,k,v = [u.unflatten(-1,(-1,64)).transpose(1,2) for u in qkv.chunk(3,-1)]
    raw = F.scaled_dot_product_attention(q,k,v,is_causal=True)
    backend = type(raw.grad_fn).__name__
    out = raw.transpose(1,2).flatten(2)
    attn_rebuild = stats(out.detach(),cache['attn'].detach())
    def attention_grad():
        return torch.autograd.grad(out,qkv,ga,retain_graph=True)[0]
    normal = dict(gather=repeat(gather_grad),sdpa=repeat(attention_grad))
    assert before==rng()
    def twin(net):
        ids2 = []
        def save_ids(module,args,y):
            ids2.append(y.detach().float().topk(2).indices)
        hooks = [layer.ff.router.register_forward_hook(save_ids) for layer in net.blocks]
        for layer in net.blocks:
            if hasattr(layer.ff.spec,'probe'):
                del layer.ff.spec.probe
        net.zero_grad(set_to_none=True)
        assert before==rng()
        with torch.autocast(device,dtype=torch.bfloat16,enabled=cuda):
            pred,bal = net(xy2[:,:-1])
            value = F.cross_entropy(pred.flatten(0,1),xy2[:,1:].reshape(-1))
        value = value+.01*bal
        for hook in hooks:
            hook.remove()
        grads = torch.autograd.grad(value,tuple(net.parameters()))
        assert not any(p.grad is not None for p in net.parameters())
        return dict(logits=stats(logits.detach(),pred.detach()),
                    changed_top2_ordered=[int((u!=v).any(-1).sum()) for u,v in zip(routes,ids2,strict=True)],
                    changed_grad={k:stats(v,w) for k,v,w in zip(names,original,grads) if not torch.equal(v,w)})
    self_check = twin(m)
    control_check = twin(control)
    assert before==rng()
    config = dict(input_stride=list(xy[:,:-1].stride()),graph=backend,dtype=str(q.dtype),torch_cuda=torch.version.cuda,
                  env=os.environ.get('CUBLAS_WORKSPACE_CONFIG') if cuda else None)
    if cuda:
        config.update(device=torch.cuda.get_device_name(),flash=torch.backends.cuda.flash_sdp_enabled(),
                      efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                      math=torch.backends.cuda.math_sdp_enabled(),cudnn=torch.backends.cuda.cudnn_sdp_enabled())
    return dict(device=device,backend=config,config=cfg,initial=meta,input_sha=data_sha,
                fresh_spec=self_check,fresh_control=control_check,params_checked=len(names),
                recipe_shape=list(recipe.shape),ids_shape=list(ids.shape),q_shape=list(q.shape),
                unique_ids=int(ids.unique().numel()),torch=str(torch.__version__),train_sha=sha,seed=25,
                length=length,batch=batch,layers=layers,d=d,loss=float(loss.detach()),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                changed_parameters=full,sdpa_forward_rebuild=attn_rebuild,last_layer=normal)


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--child',choices=['default','deterministic'])
    args=p.parse_args()
    if args.child:
        if args.child=='deterministic':
            torch.use_deterministic_algorithms(True)
        report=run(args.root,args.device)
    else:
        report = {}
        for label in ('default','deterministic'):
            path=args.output.with_suffix('.'+label+'.json')
            env=os.environ.copy()
            if label=='deterministic':
                env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
            subprocess.run([sys.executable,'-B','-m','mosaic26.a.backward_probe',str(args.root),
                            str(path),'--device',args.device,'--child',label],check=True,env=env)
            report[label]=json.loads(path.read_text())
        for key in ('initial','input_sha','config','train_sha'):
            assert report['default'][key]==report['deterministic'][key]
        args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
        sys.exit(0)
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print('changed parameter tensors',len(report['changed_parameters']),report['last_layer'])
