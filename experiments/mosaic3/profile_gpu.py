"""CUDA events, static replay and independent support batches on validation."""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench import atomic, measure, Monitor, stamp
from train import code_hashes, defaults, derived, digest, fit, gather, groups, make


def partitions(net,cfg,x,y,steps=60):
    """Device stream intervals include bubbles when host launch is late."""
    opt = torch.optim.Adam(groups(net,cfg),fused=True)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(5)] for _ in range(steps)]
    for i,marks in enumerate(events):
        opt.zero_grad(set_to_none=True)
        marks[0].record()
        a,b = net.matrices(.25**(i/(steps-1)),'ste')
        marks[1].record()
        z = x
        for aa,bb in zip(a.unbind(1),b.unbind(1)):
            z = z.bmm(aa).tanh().bmm(bb).tanh()
        logits = z.bmm(net.head)+net.bias[:,None]
        loss = F.cross_entropy(logits.flatten(0,1),y.flatten())*len(x)
        marks[2].record()
        loss.backward()
        marks[3].record()
        opt.step()
        marks[4].record()
    stamp()
    return dict(steps=steps,warmup=10,ms={name:sum(e[j].elapsed_time(e[j+1])
        for e in events[10:])/(steps-10)
        for j,name in enumerate(['matrices','forward_ce','backward','adam'])})


@torch.inference_mode()
def static_benchmark(net,x):
    hard = net.compile_hard()
    result = {}
    for n in (1,32,256):
        z = x[:,:n].clone().contiguous()
        baseline = hard(z)
        timings = dict(eager=measure(lambda:hard(z)))
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                hard(z)
        torch.cuda.current_stream().wait_stream(stream)
        t = stamp()
        with torch.cuda.graph(g,stream=stream):
            output = hard(z)
        timings['capture_s'] = stamp()-t
        g.replay()
        timings['max_error'] = (output-baseline).abs().max().item()
        timings['replay'] = measure(g.replay)
        new = z.roll(1,-1)
        z.copy_(new)
        g.replay()
        timings['new_error'] = (output-hard(new)).abs().max().item()
        result[n] = timings
    return result


def bench(method,root,out,limit):
    base = defaults(dataset='cifar',method=method,source='v03_cifar_'+method+'_100',
                    W=64,L=8,shot=20,steps=200,phase='val')
    groups_x,groups_y,_ = zip(*(gather(root,dict(base,rep=r),'train') for r in range(5)))
    q,_,_ = gather(root,base,'val')
    result = {}
    for block in (1,5,3):
        rows = []
        for first in range(0,5,block):
            ids = list(range(first,min(first+block,5)))
            seeds = [derived('map','cifar',task,100,r) for r in ids for task in base['tasks']]
            cfg = dict(base,tasks=base['tasks']*len(ids),map_seeds=seeds)
            x = torch.cat([groups_x[i] for i in ids])
            y = torch.cat([groups_y[i] for i in ids])
            net = make(cfg,out).cuda()
            stats = fit(net,cfg,x,y,limit)
            with torch.no_grad():
                p = net.compile_hard()(q.repeat(len(ids),1,1))
                pred = p.argmax(-1).cpu().byte().numpy()
                for i,r in enumerate(ids):
                    rows.append(dict(rep=r,
                        predictions=digest(pred[4*i:4*i+4].tobytes()),
                        route=digest(net.route_logits[4*i:4*i+4].argmax(-1).cpu().numpy().tobytes()),
                        addr=digest(net.addr_logits[4*i:4*i+4].argmax(-1).cpu().numpy().tobytes()),
                        group_s=stats['train_s'],peak_mb=stats['peak_mb']))
        result[block] = dict(steps=((5+block-1)//block)*base['steps'],rows=rows,
            total_s=sum(r['group_s'] for r in rows[::block]))
    net = make(base,out).cuda()
    result['profile'] = partitions(net,base,groups_x[0],groups_y[0])
    result['hard'] = static_benchmark(net,q)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('libraries',type=Path,help='val1/libraries')
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--dest',type=Path,default=Path('profile'))
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    limit = time.time()+180
    with Monitor(args.dest/'profile.monitor.json',limit):
        for m in ('ff','fl','hf','hl'):
            z = bench(m,args.data,args.libraries.parent/'logs',limit)
            z['code']=code_hashes()
            atomic(args.dest/(m+'.json'),z)
            print(m,[(k,round(z[k]['total_s'],4)) for k in (1,3,5)],flush=True)

