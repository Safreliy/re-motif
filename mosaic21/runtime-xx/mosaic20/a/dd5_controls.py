"""DD5 controls on their own 2001 prefixes, using the r32 optimizer."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from . import joint2 as j
from .scale import digest

PROFILE='d929747cea508e2546425aa759483c33d2ea9d3f8e9e3d4ebf81a6d1b2ee0741'
RECIPES={'owner': '10f3adbbd0ffc9c2823ac090e565d7ab57f97ddc9089721913ffebdfb8d2164e', 'private': '41f716092749729ac3538f58ec3993a0643275a076e2432946877fbdbbcc25e7', 'frozen': 'd7e526270927e93201176cf8b63058909cbfa713c2a5fd565d233b7d2781bf1c'}
REF='1046bcf9199e6cf5642fb441ed3311a44ea9baf2fa470e78f4cf5f53569b8655'
def records(path,cache_sha,kind):
    rows=[]
    for line in path.read_text(encoding='utf-8-sig',errors='replace').splitlines():
        try:
            r=json.loads(line)
        except ValueError:
            continue
        if not isinstance(r,dict):
            continue
        if 'doc' in r and 'nll' in r:
            r.update(id=int(r['doc']),event='dev')
        rows.append(r)
    def one(name):
        item,=[r for r in rows if r.get('event')==name]
        return item
    end,=[r for r in rows if 'path' in r and 'recipe_sha' in r and 'sha256' in r]
    assert end['profile']=='dd5' and end['seed']==2001 and end['recipe_sha']==RECIPES[kind] and end['sha256']==cache_sha
    assert end['index']==32
    assert one('plan')['dense']==[5,4]+[5]*38
    banks={r['i']:r for r in rows if r.get('event')=='hybrid'}
    assert sorted(banks)==list(range(40))
    assert sum(b['payload'] for b in banks.values())==9906634338
    for b in banks.values():
        assert hashlib.sha256(bytes(b['bits'])).hexdigest()==b['bits_sha']
    dev=[r for r in rows if r.get('event')=='dev']
    assert sorted(r['id'] for r in dev)==list(range(200048,200066))
    assert all(r['targets']==255 for r in dev)
    return banks,one('assembly')['nonrouted'],dev


def assemble(banks,sig,p,kind):
    from mosaic19.model19.teacher import Teacher
    from mosaic19.inference.stream import skeleton
    from mosaic19.inference.packed import Packed
    from mosaic20.controls.stream import load_dp
    from mosaic20.d.bench import compress
    root='E:/MosaicXIX/model'
    t=Teacher(root)
    assert p.fingerprint(t.rotary)==sig['rotary']
    layers,names=[],[]
    for i in range(32,40):
        stem='protect30' if i in (33,36,37,38) else ('keep30' if kind=='private' else 'ablate30') if i==39 else 'depth30'
        name=f'a_{stem}_{kind}_2001_L{i}'
        path=Path('runs')/(name+'.pt')
        meta=banks[i]
        assert digest(path)==meta['sha256']
        state=j.read(path)
        bits=state.pop('bits')
        assert bits==meta['bits']
        bank=j.Bank(**state).cuda()
        if kind=='frozen':
            for t0 in (bank.gate,bank.up,bank.down):
                t0.requires_grad_(False)
        if kind=='private':
            assert not bank.coeff[j.foreign(bank)].count_nonzero()
        layer,_=skeleton(t,i)
        compress(layer,p.dense('dd5')[i])
        dp=load_dp(root,i,plan={str(i):bits},batch=4)
        layer.mlp.experts=j.Routed(dp,bank)
        assert p.fingerprint(layer)==sig['layers'][i],i
        layers.append(layer.eval())
        names.append(dict(name=name,sha256=meta['sha256'],bits=bits))
    teacher=t.head().eval().requires_grad_(False)
    packed=Packed(teacher.weight,p.head_bits('dd5'))
    assert p.fingerprint(packed)==sig['head']
    student=torch.nn.Linear(teacher.in_features,teacher.out_features,bias=False,
                            device='cuda',dtype=teacher.weight.dtype).requires_grad_(False)
    for i in range(0,len(teacher.weight),2048):
        s=slice(i,i+2048)
        student.weight[s].copy_(packed.rows(s))
    mixer=compress(t.mixer(),p.mixer_bits('dd5')).eval().requires_grad_(False)
    assert p.fingerprint(mixer)==sig['mixer']
    return SimpleNamespace(t=t,layers=layers,names=names,teacher=teacher,student=student,mixer=mixer)


def run(kind,cache_sha):
    TAG=f'dd5_joint8_{kind}_2001'
    CACHE=Path(f'data/p30_pre32_dd5_{kind}_2001.pt')
    log=Path(f'summaries/p30_pre32_dd5_{kind}_2001.jsonl')
    from mosaic20.d import profile_a as p
    assert __debug__ and digest(Path(p.__file__))==PROFILE
    dest=Path('summaries')/(TAG+'.json')
    if dest.exists() or list(Path('runs').glob('a_'+TAG+'_*')):
        raise FileExistsError(TAG)
    banks,sig,dev=records(log,cache_sha,kind)
    assert digest(CACHE)==cache_sha
    old=Path('data/p30_pre32.pt')
    with patch.object(j,'Path',lambda path:CACHE if Path(path)==old else Path(path)):
        data,hashes=j.dataset(32)
    assert hashes==dict(prefix=cache_sha,ref=REF)
    m=assemble(banks,sig,p,kind)
    original=j.evaluate
    def checked(model,examples,prior=None):
        result,routes=original(model,examples,prior)
        if prior is None:
            refs={r['id']:r for r in dev}
            diffs=[r['nll_sum']-refs[r['id']]['nll'] for r in result['rows']]
            print('step0_nll_sum_diff',diffs,flush=True)
            if len(diffs)!=18 or not all(abs(x)<=1e-4 for x in diffs):
                raise ValueError('step zero')
        return result,routes
    with patch.object(j,'evaluate',checked):
        saved,out=j.fit(m,data,kind,dev,steps=720,interval=48,seed=2001)
    out.update(kind=kind,seed=2001,prefix_seed=2001,init_seed=2001,train_seed=2001,
               prefix_kind=kind,prefix_layers=list(range(32)),replaced_layers=list(range(32,40)),
               train_indices_sha=hashlib.sha256(bytes(out['train_indices'])).hexdigest(),
               selection='first minimum dev KL, interval 48, patience 3',dev_only=True,
               train_layers=list(range(32,40)),inputs=hashes,baseline=digest(log),files={},
               nonrouted=sig,profile='dd5',profile_sha=PROFILE,recipe_sha=RECIPES[kind])
    for i,state,meta in zip(range(32,40),saved,m.names,strict=True):
        if kind=='private':
            assert not state['coeff'][j.foreign(m.layers[i-32].mlp.experts.bank).cpu()].count_nonzero()
        if kind=='frozen':
            assert all(out['drift'][i-32][k]==0 for k in ('gate','up','down'))
        path=Path('runs')/f'a_{TAG}_L{i}.pt'
        with path.open('xb') as f:
            torch.save(dict(bits=meta['bits'],**state),f)
        out['files'][path.as_posix()]=digest(path)
    out['peak']=torch.cuda.max_memory_allocated()
    with dest.open('x') as f:
        json.dump(out,f,allow_nan=False)
    print(TAG,out['peak'],out['selected'],out['best']['ppl'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=RECIPES)
    parser.add_argument('cache_sha')
    args=parser.parse_args()
    from mosaic19.model19.teacher import hf
    from mosaic19.inference.attention import head_sliced
    torch.set_num_threads(1)
    torch.manual_seed(2001)
    with patch.object(hf,'eager_attention_forward',head_sliced):
        run(args.kind,args.cache_sha)
