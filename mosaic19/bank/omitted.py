"""Exact excluded-route contribution from saved teacher pairs, on CPU in FP64."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def energies(y,p,mask):
    p=p.double()
    terms=y.double()*p[...,None]
    omitted=terms*mask[...,None]
    total=terms.sum(1)
    z=omitted.sum(1)
    return dict(slots=mask.numel(),excluded=int(mask.sum()),tokens=len(mask),
                affected=int(mask.any(1).sum()),mass=float(p.sum()),
                excluded_mass=float((p*mask).sum()),slot_energy=float(terms.square().sum()),
                excluded_slot_energy=float(omitted.square().sum()),
                energy=float(total.square().sum()),excluded_energy=float(z.square().sum()),
                projection=float((total*z).sum()),retained_energy=float((total-z).square().sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suffix',default='K176_S2_R0_all_q4x131')
    args=parser.parse_args()
    torch.set_num_threads(2)
    rows=[]
    for layer in range(40):
        key=f'L{layer:02}'
        path=Path('data')/(key+'_dev.pt')
        log=json.loads(Path(f'summaries/bank_{key}_{args.suffix}.json').read_text(encoding='utf8'))
        with path.open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        assert sha==log['inputs']['dev']['sha256']
        data=torch.load(path,weights_only=True,map_location='cpu')
        assert data['layer']==layer and len(data['ids'])==1024
        mask=~torch.isin(data['ids'].long(),torch.tensor(log['centers']))
        doc=torch.tensor(list(map(int,data['doc'])))
        values={}
        for d in doc.unique().tolist():
            subset=doc==d
            values[str(d)]=energies(data['y'][subset],data['p'][subset],mask[subset])
        rows.append(dict(layer=layer,dev=sha,bank=log['sha256'],docs=values))
    path=Path(f'summaries/omitted_{args.suffix}.json')
    path.write_text(json.dumps(rows,allow_nan=False),encoding='utf8')
    print(path,len(rows),sum(v['excluded'] for row in rows for v in row['docs'].values()))


if __name__=='__main__':
    main()
