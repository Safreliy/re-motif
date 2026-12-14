"""Forward-only replay, original T=4 N=500 order, four stored fixed-flat maps."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch
from controls import pixels
from model import Mosaic
import data

PREFIX = 'main_cifar_ff_202_20_2_'
TASKS = (16,17,18,19)


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def maps(folder):
    if (folder/'models.jsonl.gz').exists():
        with gzip.open(folder/'models.jsonl.gz','rt') as f:
            found = {v['id']:v for v in map(json.loads,f) if v['id'].startswith(PREFIX)}
        return [found[PREFIX+str(t)] for t in TASKS]
    paths = [folder/'models'/(PREFIX+str(t)+'.json') for t in TASKS]
    return [json.loads(p.read_bytes()) for p in paths]


def inputs(data_root,device):
    records = [data.load(data_root,'cifar',t,'test') for t in TASKS]
    x = torch.stack([pixels(torch.from_numpy(a).to(device),64) for a,b,c in records])
    pos = records[2][2].tolist().index(4892)
    assert pos==239 and records[2][1][pos]==2
    return x,[data.idhash(ids) for a,b,ids in records]


def model(nets,device,dtype):
    assert all(net['bank']==nets[0]['bank'] and net['route']=='fixed'
               and not net['hier'] and net['W']==64 and net['L']==8 for net in nets)
    net = Mosaic(W=64,L=8,K=16,M=8,T=4,C=5,seed=202,
                 route='fixed',library=dict(bank=torch.tensor(nets[0]['bank'])))
    get = lambda name:torch.tensor([n[name] for n in nets])
    net.head.copy_(get('head'))
    net.bias.copy_(get('bias'))
    net.addr_logits.zero_().scatter_(-1,get('indices').unsqueeze(-1),1.)
    assert net.route_logits.argmax(-1).equal(get('routes'))
    return net.to(device=device,dtype=dtype).compile_hard()


def evaluate(program,x):
    scores = program(x)
    logits = scores[2,239]
    trace = []
    for a,b in zip(program.a.unbind(1),program.b.unbind(1)):
        x = x.bmm(a).tanh().bmm(b).tanh()
        trace.append(x[2,239].tolist())
    return dict(logits=logits.tolist(),pred=int(logits.argmax()),gap=float(logits[2]-logits[0]),
                pred_hash=[sha(v) for v in scores.argmax(-1).byte()],trace=trace)


@torch.inference_mode()
def run(root,folder,device):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    nets = maps(folder)
    x,ids = inputs(root,device)
    assert x.shape==(4,500,64)
    program = model(nets,device,torch.float32)
    runs = dict(original=evaluate(program,x))
    cpu_x,_ = inputs(root,'cpu')
    runs['host_pool'] = evaluate(program,cpu_x.to(device))
    runs['cpu_from_device_pool'] = evaluate(model(nets,'cpu',torch.float32),x.cpu())
    runs['device64'] = evaluate(model(nets,device,torch.float64),x.double())
    runs['cpu64'] = evaluate(model(nets,'cpu',torch.float64),x.double().cpu())
    return dict(torch=str(torch.__version__),device=device,ids=ids,
                pooled=x[2,239].tolist(),cpu_pooled=cpu_x[2,239].tolist(),
                max_pool_error=float((x.cpu()-cpu_x).abs().max()),
                matrix_hashes=[sha(t) for t in (program.a,program.b,program.head,program.bias)],
                results=runs)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('main',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a = p.parse_args()
    result = run(a.data,a.main,a.device)
    for name,z in result['results'].items():
        print(name,z['gap'],z['pred'])
    a.output.write_text(json.dumps(result,indent=1)+'\n')
