"""Replay the trained bank once and decompose the effect of noncenters."""
import hashlib
import json
from pathlib import Path
import torch
from . import Bank, predict


def terms(y, pred, p, outside):
    weight = p.double().unsqueeze(-1)
    mask = outside.unsqueeze(-1)
    truth = y.double()*weight
    est = pred.double()*weight
    c = ((est-truth)*~mask).sum(1)
    z = (truth*mask).sum(1)
    b = (est*mask).sum(1)
    def norm(x):
        return x.square().sum().item()
    return dict(power=norm(truth.sum(1)), centers=norm(c), omitted=norm(z),
                estimate=norm(b), isolated=norm(b-z), cross=2*(c*b).sum().item(),
                drop=norm(c-z), full=norm(c+b-z))


@torch.no_grad()
def main():
    rows = []
    for i in range(40):
        name = f'L{i:02}_K176_S2_R0_all_q4x131'
        log = json.loads(Path(f'summaries/bank_{name}.json').read_bytes())
        dev = Path(f'data/L{i:02}_dev.pt')
        for path,sha in [(dev,log['inputs']['dev']['sha256']), (Path(log['path']),log['sha256'])]:
            with path.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest() == sha
        data = torch.load(dev,map_location='cpu',weights_only=True)
        state = dict(Bank(log['path']).named_buffers())
        route = data['ids'].long()
        outside = ~torch.isin(route,torch.tensor(log['centers']))
        pred = torch.cat([predict(state,x.cuda(),r.cuda()).cpu()
                          for x,r in zip(data['x'].split(256),route.split(256))])
        del state
        doc = torch.tensor(list(map(int,data['doc'])))
        docs = {}
        for d in doc.unique().tolist():
            s = doc == d
            docs[str(d)] = terms(data['y'][s],pred[s],data['p'][s],outside[s])
        rows.append(dict(layer=i,bank=log['sha256'],dev=log['inputs']['dev']['sha256'],docs=docs))
    Path('summaries/cross176.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf8')


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
