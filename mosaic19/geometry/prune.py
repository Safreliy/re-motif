"""Static top-K by p² energy. Measure exact teacher-output pruning on common dev."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def evaluate(cal,dev,k):
    p = cal['p'].float()
    e = torch.zeros(256)
    e.scatter_add_(0,cal['ids'].long().flatten(),
                   (cal['y'].float().square().sum(-1)*p.square()).flatten())
    keep = torch.zeros(256,dtype=torch.bool)
    keep[e.topk(k).indices] = True
    y = dev['y'].float()*dev['p'].float().unsqueeze(-1)
    target = y.sum(1)
    residual = (y*(~keep[dev['ids'].long()]).unsqueeze(-1)).sum(1)
    stats = torch.stack([residual.square().sum(1),target.square().sum(1)],1).double()
    docs = {}
    for doc,row in zip(dev['doc'],stats):
        docs.setdefault(str(doc),torch.zeros(2,dtype=torch.double)).add_(row)
    return dict(centers=keep.nonzero().flatten().tolist(),docs={k:t.tolist() for k,t in docs.items()},
                nmse=float(stats[:,0].sum()/stats[:,1].sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,required=True)
    tag = f'L{parser.parse_args().layer:02d}'
    torch.set_num_threads(4)
    src = json.loads(Path(f'summaries/extend_{tag}.json').read_text())['inputs']
    batches = []
    for inp,(base,split) in zip(src,[('data','calibration'),('data/full','calibration'),('data/full','dev')]):
        path = Path(base)/f'{tag}_{split}.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==inp['sha256']
        batches.append(torch.load(path,map_location='cpu',weights_only=True))
    small,large,dev = batches
    assert set(small['doc'])<set(large['doc']) and set(large['doc']).isdisjoint(dev['doc'])
    output = dict(inputs=src,runs=[evaluate(cal,dev,176) for cal in (small,large)])
    Path(f'summaries/prune_{tag}.json').write_text(json.dumps(output,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
