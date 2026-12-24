"""L00 development pilot. Set PYTHONPATH to the extracted XXV b/reserve."""
import json
import sys
import time
from pathlib import Path
import torch
from torch import nn
from pilot import RoutedBank, ratios, scores, digest, write_json

MODES = ('adaptive','static','random','planned','shared','private64','shared252','shared220r8')


class Bank(nn.Module):
    """228 shared neurons and 24 reserved copies of both projections."""
    def __init__(self, mode, seed):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.empty(252,768))
        nn.init.uniform_(self.weight[:,:384], -384**-.5, 384**-.5)
        nn.init.uniform_(self.weight[:,384:], -228**-.5, 228**-.5)
        self.links = nn.Parameter(1 + .1*torch.randn(4,228))
        self.register_buffer('index', torch.arange(228).repeat(4,1))
        self.register_buffer('score', torch.zeros_like(self.links))
        self.order = torch.randperm(912,generator=torch.Generator().manual_seed(seed))
        if mode == 'static':
            self.split(None,24)

    def all(self,x,disable=None):
        w = self.weight[self.index]
        if torch.is_grad_enabled():
            self.local = w
            w.retain_grad()
        hidden = (x @ w[:,:,:384].transpose(1,2)).relu().square()
        return ((hidden*self.links[:,None]) @ w[:,:,384:]).transpose(0,1)

    @torch.no_grad()
    def observe(self):
        grad = self.local.grad
        # Negative dot product of per-consumer gradients against other users.
        conflict = (grad*(grad-grad.sum(0))).sum(-1).clamp_min(0)
        self.score.lerp_(conflict.sqrt(), .1)

    @torch.no_grad()
    def split(self,opt,count):
        start = int(self.index.max())+1
        if self.mode == 'adaptive':
            order = self.score.flatten().argsort(descending=True,stable=True)
        elif self.mode == 'planned':
            order = torch.arange(228)+torch.arange(228)%4*228
        else:
            order = self.order
        used = set(torch.where(self.index>=228)[1].tolist())
        chosen = []
        for edge in order.tolist():
            consumer, neuron = divmod(edge,228)
            if neuron in used:
                continue
            if self.mode == 'adaptive' and self.score[consumer,neuron] <= 0:
                break
            slot = start+len(chosen)
            self.weight[slot].copy_(self.weight[neuron])
            if opt is not None:
                for key in ('exp_avg','exp_avg_sq'):
                    state = opt.state[self.weight][key]
                    state[slot].copy_(state[neuron])
            self.index[consumer,neuron] = slot
            used.add(neuron)
            chosen.append([consumer,neuron,float(self.score[consumer,neuron])])
            if len(chosen)==count:
                break
        return chosen


def run(root,out,seed,mode,data):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    bank = mode in MODES[:5] or mode == 'replay'
    model = Bank(mode,seed) if bank else RoutedBank(mode)
    if mode == 'replay':
        ref = torch.load(out/f'adaptive-{seed}.pt',weights_only=True)['params']
        model.index.copy_(ref['index'])
        for c,n in torch.nonzero(model.index >= 228):
            with torch.no_grad():
                model.weight[model.index[c,n]].copy_(model.weight[n])
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    trace,events = [],[]
    fit = data['fit']
    start = time.monotonic()
    for step in range(1,193):
        idx = torch.randint(len(fit['x']),(128,),generator=gen)
        x = fit['x'][idx]
        opt.zero_grad(set_to_none=True)
        loss = sum(ratios(model.all(x),fit['y'][idx],fit['gate'][idx]))*.5
        loss.backward()
        if bank and step<=128:
            model.observe()
        opt.step()
        if mode in ('adaptive','random','planned') and step in (32,64,96,128):
            with torch.no_grad():
                before = model.all(x)
                added = model.split(opt,6)
                assert torch.equal(before,model.all(x))
                events.append(dict(step=step,added=added))
        if step in (8,16,32,64,96,128,160,192):
            trace.append(dict(step=step,**{k:scores(model,v) for k,v in data.items()}))
    name = f'{mode}-{seed}'
    saved = out/(name+'.pt')
    torch.save(dict(params=model.state_dict(),mode=mode,seed=seed,ids=[143,72,83,64]),saved)
    restored = Bank(mode,seed) if bank else RoutedBank(mode)
    restored.load_state_dict(torch.load(saved,weights_only=True)['params'])
    assert scores(restored,data['cal'])==trace[-1]['cal']
    row = dict(seed=seed,mode=mode,trace=trace,events=events,seconds=time.monotonic()-start,
               sha=digest(saved),params=sum(p.numel() for p in model.parameters()))
    write_json(out/(name+'.json'),row)
    print(name,round(row['seconds'],2),[round(trace[i]['cal']['mix_nmse'],5) for i in (3,7)],flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root,out = map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    inputs = json.loads((root/'inputs.json').read_text())
    data = {}
    for part in ('fit','cal'):
        path = root/(part+'.pt')
        assert digest(path)==inputs[part]['sha256']
        raw = torch.load(path,weights_only=True)
        assert raw['ids'].tolist()==[143,72,83,64]
        data[part] = {k:raw[k].float() for k in ('x','y','gate')}
    for seed in map(int,[s for s in sys.argv[3:] if s!='--replay']):
        for mode in (('replay',) if '--replay' in sys.argv else MODES):
            run(root,out,seed,mode,data)
