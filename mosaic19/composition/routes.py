"""Count occupied calls on captured teacher prefixes using only saved bank maps."""
import argparse
import json
from pathlib import Path
import torch
from .bench import load,sha


def counts(route,p,ids,c,k):
    n=len(route)
    keys=ids[route].flatten(1)
    weights=(c[route]*p[...,None]).flatten(1)
    valid=torch.zeros(n,k,dtype=torch.bool).scatter_(1,keys,True)
    beta=torch.zeros(n,k).scatter_add_(1,keys,weights)
    occupied=valid.sum(1)
    live=(beta!=0).sum(1)
    return dict(tokens=n,naive=keys.numel(),union=int(occupied.sum()),
                live=int(live.sum()),cap8=int(live.clamp_max(8).sum()),
                hist=occupied.bincount().tolist(),active=int(valid.any(0).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suffix',default='K176_S2_R0_all_q4x131')
    parser.add_argument('--layers',nargs='+',type=int,default=list(range(40)))
    args=parser.parse_args()
    torch.set_num_threads(1)
    rows=[]
    for layer in args.layers:
        tag=f'L{layer:02d}_{args.suffix}'
        summary=json.loads(Path('summaries',f'bank_{tag}.json').read_text('utf-8-sig'))
        path=Path('data',f'L{layer:02d}_dev.pt')
        digest=sha(path)
        assert summary['inputs']['dev']['sha256']==digest
        dev=load(path)
        assert dev['layer']==layer
        ids=torch.tensor(summary['ids'],dtype=torch.long)
        c=torch.tensor(summary['coef'],dtype=torch.float32)
        row=counts(dev['ids'],dev['p'].float(),ids,c,summary['args']['k'])
        rows.append(dict(layer=layer,dev_sha=digest,map_sha=summary['sha256'],**row))
    out=Path('summaries',f'routes_{args.suffix}.json')
    out.write_text(json.dumps(rows,allow_nan=False))
    print(len(rows),sum(r['union'] for r in rows)/sum(r['tokens'] for r in rows))


if __name__=='__main__':
    main()
