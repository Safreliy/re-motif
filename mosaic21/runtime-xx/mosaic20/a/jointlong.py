"""Matched restarts of the protected two-layer pilot, including owner-only."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import torch
from .compact import foreign
from .head import read
from .joint2 import assemble,dataset,evaluate,fit
from .scale import digest


def run(kind,tag,dest):
    root=Path('summaries')
    baseline=root/'r23_p30shared.jsonl'
    logs=list(map(json.loads,baseline.read_bytes().splitlines()))
    data,hashes=dataset()
    m=assemble(kind,logs)
    ref=json.loads((root/'joint2_shared.json').read_bytes())
    assert hashes==ref['inputs'] and digest(baseline)==ref['baseline']
    if kind=='owner':
        state,stage=fit(m,data,kind,logs)
        assert stage['source']==ref['source']
        assert stage['train_indices']==ref['train_indices'][:len(stage['train_indices'])]
        assert abs(stage['initial']['kl']-ref['initial']['kl'])<1e-7
        for g,h in zip(stage['grad'],ref['grad']):
            assert abs(g['coeff']-h['coeff'])<1e-6
    else:
        stage=json.loads((root/f'joint2_{kind}.json').read_bytes())
        assert stage['inputs']==hashes and stage['source']==m.names
        state=[]
        for i,meta in zip((38,39),m.names):
            src=Path('runs')/f'a_joint2_{kind}_2001_L{i}.pt'
            assert stage['files'][str(src)]==digest(src)
            bank=read(src)
            assert bank.pop('bits')==meta['bits']
            state.append(bank)
    banks=[layer.mlp.experts.bank for layer in m.layers]
    for b,s in zip(banks,state,strict=True):
        b.load_state_dict(s)
    saved,out=fit(m,data,kind,logs,steps=576,interval=48,offset=144)
    assert abs(out['initial']['kl']-stage['best']['kl'])<1e-7
    out.update(stage1=stage,kind=kind,inputs=hashes,baseline=digest(baseline),files={})
    if kind=='shared':
        with torch.no_grad():
            for b,s in zip(banks,saved):
                b.load_state_dict(s)
                ext=foreign(b)
                b.coeff[ext]=b.coeff[ext].roll(1)
            out['perm']=evaluate(m,data['dev'])[0]
    for i,bank,meta in zip((38,39),saved,m.names):
        p=Path('runs')/f'a_{tag}_2001_L{i}.pt'
        torch.save(dict(bits=meta['bits'],**bank),p)
        out['files'][str(p)]=digest(p)
    out['peak']=torch.cuda.max_memory_allocated()
    dest.write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(tag,out['peak'],out['selected'],out['best']['ppl'],flush=True)


if __name__=='__main__':
    from mosaic19.model19.teacher import hf
    from mosaic19.inference.attention import head_sliced
    parser=argparse.ArgumentParser()
    parser.add_argument('--kind',required=True,choices=['shared','owner','links','last','private','frozen'])
    kind=parser.parse_args().kind
    tag='jointlong_'+kind
    dest=Path('summaries')/f'{tag}.json'
    if dest.exists() or list(Path('runs').glob(f'a_{tag}_*')):
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(2001)
    with patch.object(hf,'eager_attention_forward',head_sliced):
        run(kind,tag,dest)
