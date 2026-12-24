import argparse, io, json
import torch
from .model import LM

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cpu')
    p.add_argument('--kind',default='mid')
    p.add_argument('--halves',action='store_true')
    p.add_argument('--transfer',action='store_true')
    for k,v in dict(d=128,layers=2,length=64,batch=4,steps=6).items():
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(26)
    cfg=dict(kind=a.kind,d=a.d,layers=a.layers,length=a.length,transfer=a.transfer,halves=a.halves)
    model=LM(**cfg).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    x=torch.randint(256,(a.batch,a.length+1),device=a.device)
    events=[]
    for step in range(1,a.steps+1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(a.device,dtype=torch.bfloat16,enabled=x.is_cuda):
            z,aux=model(x[:,:-1])
            loss=torch.nn.functional.cross_entropy(z.flatten(0,1),x[:,1:].flatten())
        (loss+.01*aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        events.extend(model.update(opt,step,a.steps))
    buf=io.BytesIO()
    torch.save(dict(model=model.state_dict(),config=cfg,opt=opt.state_dict(),step=step),buf)
    buf.seek(0)
    state=torch.load(buf,weights_only=True)
    check=LM(**state['config']).to(a.device)
    check.load_state_dict(state['model'])
    with torch.no_grad():
        y=model(x[:,:-1])[0]
        torch.testing.assert_close(y,check(x[:,:-1])[0],rtol=0,atol=0)
        if a.kind in ('full','spec'):
            for b in check.blocks:
                b.ff.spec.mask.zero_()
            assert (check(x[:,:-1])[0]-y).abs().max()>0
    print(json.dumps(dict(config=cfg,params=sum(p.numel() for p in model.parameters()),
                          loss=loss.item(),events=len(events),reload=True)))

if __name__=='__main__':
    main()
