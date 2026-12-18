"""Train size diagnostic. Freeze pilot centres, map and loss weights."""
import argparse
import json
from pathlib import Path
import torch
from .fit import initialize,evaluate
from .hybrid import expand,calibrate
from .run import digest
from .analyze import paired


def take(sample,mask):
    return tuple(x[mask] for x in sample)


def main():
    from mosaic19.model19 import load_experts
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',type=Path,default=Path('data/full'))
    args=parser.parse_args()
    root=Path('summaries')
    prior=json.loads((root/'bank_L20_K176_S2_R0_all_q4x131.json').read_text())
    log=dict(inputs={},prior=prior['sha256'],runs={})
    if digest(Path(prior['path']))!=prior['sha256']:
        raise ValueError('prior checkpoint mismatch')

    def read(split,small=False):
        path=(Path('data') if small else args.full)/f'L20_{split}.pt'
        sha=digest(path)
        d=torch.load(path,map_location='cpu',weights_only=True)
        assert d['layer']==20
        docs=list(map(str,d['doc']))
        labels=sorted(set(docs))
        if small:
            assert sha==prior['inputs'][split]['sha256']
        else:
            assert len(labels)==(82 if split=='train' else 17)
            assert set(prior['inputs'][split]['docs'])<=set(labels)
        log['inputs'][('pilot_' if small else '')+split]=dict(sha=sha,docs=labels,tokens=len(docs))
        ids=torch.tensor([int(k) for k in docs],device='cuda')
        return tuple(d[k].cuda() for k in ('x','ids','p','y')),ids

    pilot,_=read('train',True)
    train,_=read('train')
    cal,doc=read('calibration')
    original,_=read('calibration',True)
    mask=~torch.isin(doc,torch.tensor(list(map(int,prior['inputs']['calibration']['docs'])),device='cuda'))
    cal,doc=take(cal,mask),doc[mask]
    assert len(doc.unique())==13
    freq=pilot[1].flatten().bincount(minlength=256)
    assert freq.tolist()==prior['freq']
    log['rare_threshold']=int(freq.median())
    weights=dict(zip(('gate','up','down'),load_experts('model',20,device='cuda')))
    centers=torch.tensor(prior['centers'],device='cuda')
    init,_=initialize(weights,original,176,2,centers)
    state=torch.load(prior['path'],map_location='cuda',weights_only=True)
    assert torch.equal(init['ids'],state['ids'])
    state['coef']=init['coef']
    state['gain'].fill_(1)
    del weights,original,init
    bank=expand(state)
    del state
    checkpoints={}
    for key,sample in [('8',pilot),('82',train)]:
        saved=dict.fromkeys((0,16,32,64,128))
        saved[0]=bank
        _,history=calibrate(bank,sample,128,128,1901,snapshots=saved,reference=(pilot[1],pilot[3]))
        scores={t:evaluate(b,cal,doc,freq)['moe_nmse'] for t,b in saved.items()}
        best=min(scores,key=scores.get)
        checkpoints[key]=dict(selected=saved[best],last=saved[128])
        log['runs'][key]=dict(history=history,calibration=scores,selected_step=best)
        print(key,scores,best,flush=True)
    dev,doc=read('dev')
    labels=[set(log['inputs'][split]['docs']) for split in ('train','calibration','dev')]
    assert sum(map(len,labels))==len(set.union(*labels))
    log['initial']=evaluate(bank,dev,doc,freq)
    for key,models in checkpoints.items():
        record=log['runs'][key]
        for name,b in models.items():
            record[name]=evaluate(b,dev,doc,freq)
            record[name+'_ci_initial']=paired(log['initial']['docs'],record[name]['docs'])
    for name in ('selected','last'):
        log[name+'_ci_82_minus_8']=paired(log['runs']['8'][name]['docs'],log['runs']['82'][name]['docs'])
    log['allocated']=torch.cuda.max_memory_allocated()
    log['reserved']=torch.cuda.max_memory_reserved()
    (root/'size20.json').write_text(json.dumps(log,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
