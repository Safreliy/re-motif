"""Replay fixed validation batch across platforms. Never touches test images."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from device_probe import F, Mosaic, derived, inputs, groups, defaults, sha

SEEDS = [derived('map','cifar',t,100,0) for t in range(12,16)]


def init(library):
    table = {k:torch.tensor(v) for k,v in json.loads(library.read_bytes()).items()}
    return Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,seed=100,hier=True,route='learned',
                  map_seed=SEEDS,library=table)


def adapt(a, fixed, mode, deadline):
    native = mode=='native'
    device = a.device
    net = init(a.library)
    x,y,_ = inputs(a.data,device,'train')
    q,_,_ = inputs(a.data,device,'val')
    def arr(z):
        return z.detach().cpu().numpy().copy()
    values = {}
    if native:
        for name,v in net.named_parameters():
            values['generated_'+name] = arr(v)
        for k,z in zip(('x','y','q'),(x,y,q)):
            values['native_'+k+'_hash'] = sha(z)
        values['seeds'] = np.asarray(SEEDS,dtype=np.int64)
        values['torch'] = str(torch.__version__)
        values['byteorder'] = sys.byteorder
    else:
        assert np.array_equal(arr(y),fixed['y'])
        x,y,q = (torch.from_numpy(fixed[k]).to(device) for k in ('x','y','q'))
        if mode!='host_only':
            with torch.no_grad():
                for k,v in net.named_parameters():
                    v.copy_(torch.from_numpy(fixed[k]))
                net.initial_routes.copy_(net.route_logits.argmax(-1))
    net.to(device)
    for k,v in list(net.named_parameters())+[('bank',net.bank),('defs',net.defs),('x',x),('y',y),('q',q)]:
        values[mode+'_init_'+k] = sha(v)
    split = mode=='shared_split' or (native and device=='cpu')
    opts = ([dict(params=[p],lr=.1 if k.endswith('logits') else .02)
             for k,p in net.named_parameters()] if split else groups(net,defaults(dataset='cifar',method='hl')))
    opt = torch.optim.Adam(opts,fused=not split,foreach=False)
    for i in range(200):
        if time.time()>deadline:
            raise TimeoutError(mode)
        opt.zero_grad(set_to_none=True)
        z = net(x,tau=.25**(i/199))
        loss = F.cross_entropy(z.flatten(0,1),y.flatten())*4
        loss.backward()
        if i==0:
            values[mode+'_logits'] = arr(z)
            values[mode+'_loss'] = arr(loss)
            for k,p in net.named_parameters():
                values[mode+'_grad_'+k] = arr(p.grad)
        opt.step()
        if i==0:
            for k,p in net.named_parameters():
                values[mode+'_step_'+k] = arr(p)
    with torch.inference_mode():
        values[mode+'_addr'] = arr(net.addr_logits.argmax(-1).byte())
        values[mode+'_routes'] = arr(net.route_logits.argmax(-1).byte())
        values[mode+'_pred'] = arr(net.compile_hard()(q).argmax(-1).byte())
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','library','start','result'):
        p.add_argument(k,type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    deadline = time.time()+150
    if not a.start.exists() and a.device=='cpu':
        x,y,_ = inputs(a.data,'cpu','train')
        q,_,_ = inputs(a.data,'cpu','val')
        np.savez_compressed(a.start,x=x.numpy(),y=y.numpy(),q=q.numpy(),
                            **{k:v.detach().numpy() for k,v in init(a.library).named_parameters()})
    fixed = dict(np.load(a.start,allow_pickle=False))
    out = {}
    for mode in ['native','shared_split','shared_fused']+(['host_only'] if a.device=='cuda' else []):
        out.update(adapt(a,fixed,mode,deadline))
        np.savez_compressed(a.result,**out)
        print(mode,flush=True)


if __name__=='__main__':
    main()
