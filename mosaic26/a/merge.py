"""Post-pilot training extension with gradual removal and optional reassignment."""
import copy
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from .tiny import digest, evaluate, train


def ranked(s):
    scores = s.score.flatten()
    old = s.mask.flatten()
    low = scores.masked_fill(~old,torch.inf).argsort(stable=True)[:3]
    high = scores.masked_fill(old,-torch.inf).argsort(descending=True,stable=True)[:3]
    n = int((scores[high]>scores[low]).sum())
    return low[:n],high[:n]


def extend(net,opt,mode,seq,cal):
    net,opt = copy.deepcopy((net,opt))
    plans = []
    for block in net.blocks:
        s = block.ff.spec
        low,high = ranked(s)
        plans.append((low,high,s.delta.detach().flatten()[low].clone()))
        assert opt.state[s.delta]['step']==192
    trace = []
    for j,xy in enumerate(seq,1):
        opt.zero_grad()
        z,a = net(xy[:,:-1])
        loss = F.cross_entropy(z.transpose(1,2),xy[:,1:])
        (loss+.01*a).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        # Keep the original horizon. All four opening stages are over.
        assert not net.update(opt,192+j,192)
        with torch.no_grad():
            if mode!='keep' and j<=8:
                for block,(low,_,initial) in zip(net.blocks,plans):
                    block.ff.spec.delta.flatten()[low] = initial*(1-j/8)
            if j==8:
                before = net(xy[:,:-1])[0]
                if mode!='keep':
                    for block,(low,high,_) in zip(net.blocks,plans):
                        ff = block.ff
                        s = ff.spec
                        remove = torch.zeros_like(s.mask)
                        remove.flatten()[low] = True
                        prior = copy.deepcopy(opt.state[s.delta])
                        s.merge(ff.recipe,opt,remove)
                        if mode=='reassign':
                            s.mask.flatten()[high] = True
                        for key in ('exp_avg','exp_avg_sq'):
                            v = opt.state[s.delta][key]
                            assert not v[remove].count_nonzero()
                            assert torch.equal(v[~remove],prior[key][~remove])
                        assert opt.state[s.delta]['step']==200
                assert torch.equal(before,net(xy[:,:-1])[0])
            if j in (8,16,24):
                trace.append(dict(step=192+j,nll=evaluate(net,cal),
                    count=sum(int(b.ff.spec.mask.sum()) for b in net.blocks)))
    return dict(mode=mode,trace=trace,plans=[dict(low=l.tolist(),high=h.tolist()) for l,h,_ in plans])


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data,out = map(Path,sys.argv[1:3])
    out.mkdir(exist_ok=True,parents=True)
    ref = json.loads(Path(__file__).with_name('tiny.json').read_text())
    def read(name):
        p = data/(name+'.bin')
        assert digest(p)==ref['inputs'][name]
        return torch.from_file(str(p),size=p.stat().st_size,dtype=torch.uint8)
    x = read('train')
    order = torch.randperm((len(x)-1)//64,generator=torch.Generator().manual_seed(2500))[:216*8]
    seq = x.unfold(0,65,64)[order].long().view(216,8,65)
    cal = read('cal').view(-1,4097)[:2].unfold(1,65,64).reshape(-1,65).long()
    for seed in map(int,sys.argv[3:]):
        net,opt = train(seed,'adaptive',seq[:192],cal,out)
        expected = next(r for r in ref['runs'] if r['seed']==seed and r['mode']=='adaptive')
        assert evaluate(net,cal)==expected['curve'][-1]['nll']
        results = []
        for mode in ('keep','close','reassign'):
            row = extend(net,opt,mode,seq[192:],cal)
            results.append(row)
            print(seed,mode,row['trace'][-1],flush=True)
        assert results[0]['plans']==results[1]['plans']==results[2]['plans']
        (out/f'merge-{seed}.json').write_text(json.dumps(dict(seed=seed,results=results)))
