"""Independent CPU checks for the cal-only zero-delta intervention."""
import hashlib
import json
from pathlib import Path
import torch
from mosaic26.a import control as control_module
from mosaic26.a.control import Control
from mosaic26.b.model import LM


def make(cls, **cfg):
    torch.manual_seed(25)
    return cls(kind='spec', halves=True, **cfg)


def digest(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()+b'\0')
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def check():
    torch.set_num_threads(1)
    sha=digest(make(LM,d=512,layers=10,length=256))
    assert sha==digest(make(Control,d=512,layers=10,length=256))
    cfg=dict(d=64,layers=2,length=32)
    normal,manual,control=[make(cls,**cfg) for cls in (LM,LM,Control)]
    models=[normal,manual,control]
    opts=[torch.optim.AdamW(m.parameters(),lr=.0006,betas=(.9,.95),weight_decay=.1)
          for m in models]
    gen=torch.Generator().manual_seed(2500)
    edits=0
    for step in range(1,49):
        x=torch.randint(256,(4,33),generator=gen)
        records=[]
        for m,opt in zip(models,opts):
            opt.zero_grad(set_to_none=True)
            y,aux=m(x[:,:-1])
            loss=torch.nn.functional.cross_entropy(y.flatten(0,1),x[:,1:].reshape(-1))
            (loss+.01*aux).backward()
            if m is manual:
                for block in m.blocks:
                    block.ff.spec.delta.grad.zero_()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
            events=m.update(opt,step,48)
            records.append((loss.item(),norm.item(),events,digest(m)))
        assert records[1]==records[2]
        if step<=8:
            assert records[0]==records[2]
        if step==9:
            assert records[0][-1]!=records[2][-1]
        edits+=len(records[2][2])
        for block in control.blocks:
            delta=block.ff.spec.delta
            assert not delta.count_nonzero()
            assert not opts[2].state[delta]['exp_avg'].count_nonzero()
        if step==20:
            control=make(Control,**cfg)
            control.load_state_dict(models[2].state_dict())
            opt=torch.optim.AdamW(control.parameters())
            opt.load_state_dict(opts[2].state_dict())
            models[2],opts[2]=control,opt
    assert edits==8 and all(b.ff.spec.mask.sum()==12 for b in control.blocks)
    return dict(initial_d512_sha=sha,seed=25,small_steps=48,first_edit=8,
                reload=20,edits=edits,final_d64_sha=digest(control),torch=str(torch.__version__),
                control_code=hashlib.sha256(Path(control_module.__file__).read_bytes()).hexdigest())


if __name__=='__main__':
    print(json.dumps(check(),indent=2))
