"""DD5 pilot on fixed shared 2001 prefix, using the r32 optimizer."""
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
BASE='f9a98efbe61fe0b735d5a68dfeccb85bb5eee9a37fcf68e3777ad3fc085aabc0'
REF='1046bcf9199e6cf5642fb441ed3311a44ea9baf2fa470e78f4cf5f53569b8655'
CACHE=Path('data/p30_pre24_dd5_shared_2001.pt')
from .dd5_equiv import Recompute,compare


def records(path,cache_sha):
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
    assert end['profile']=='dd5' and end['seed']==2001 and end['recipe_sha']==BASE and end['sha256']==cache_sha
    assert end['index']==24
    boundary=one('boundary')
    assert boundary['positions']==16896 and boundary['counts']==dict(train=48,dev=18)
    assert boundary['reference']=='591258453d811507739165b8667494f01644bbf82c08849946793f92a7506528'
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


def assemble(banks,sig,p):
    from mosaic19.model19.teacher import Teacher
    from mosaic19.inference.stream import skeleton
    from mosaic19.inference.packed import Packed
    from mosaic20.controls.stream import load_dp
    from mosaic20.d.bench import compress
    root='E:/MosaicXIX/model'
    t=Teacher(root)
    assert p.fingerprint(t.rotary)==sig['rotary']
    layers,names=[],[]
    for i in range(24,40):
        stem='protect30' if i in (25,28,29,33,36,37,38) else 'keep30' if i==39 else 'depth30'
        name=f'a_{stem}_shared_2001_L{i}'
        path=Path('runs')/(name+'.pt')
        meta=banks[i]
        assert digest(path)==meta['sha256']
        state=j.read(path)
        bits=state.pop('bits')
        assert bits==meta['bits']
        bank=j.Bank(**state).cuda()
        layer,_=skeleton(t,i)
        compress(layer,p.dense('dd5')[i])
        dp=load_dp(root,i,plan={str(i):bits},batch=4)
        layer.mlp.experts=j.Routed(Recompute(dp),bank)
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


def run(log,cache_sha,mode):
    TAG=f'dd5_joint16_{mode}_2001'
    kind='owner' if mode=='owner' else 'shared'
    assert digest(Path(__file__).with_name('dd5_equiv.py'))=='51c48d34240e0d7d305192c58dd09e656421c0dfee6cfc8d57060e9c3b5c4cae'
    eq=json.loads(Path('summaries/dd5_equiv.json').read_bytes())
    assert eq['calls']==[dict(owner=1,dp=1),dict(owner=1,dp=2)] and len(eq['max_abs'])==12 and not any(eq['max_abs'].values())
    if mode!='probe':
        probe=json.loads(Path('summaries/dd5_joint16_probe_2001.json').read_bytes())
        assert probe['peak']<14*2**30 and probe['inputs']['prefix']==cache_sha and len(probe['train_indices'])==2
        assert probe['baseline']==digest(log) and probe['finite_second']
        assert len(probe['second_grad'])==16 and all(0<x<float('inf') for g in probe['second_grad'] for x in g.values())
        assert probe['equivalence_L24']['max_abs']==eq['max_abs']
        assert probe['equivalence_L24']['calls']==eq['calls']
    if mode=='owner':
        shared=json.loads(Path('summaries/dd5_joint16_shared_2001.json').read_bytes())
        assert shared['inputs']['prefix']==cache_sha
    from mosaic20.d import profile_a as p
    assert __debug__ and digest(Path(p.__file__))==PROFILE
    dest=Path('summaries')/(TAG+'.json')
    if dest.exists() or list(Path('runs').glob('a_'+TAG+'_*')):
        raise FileExistsError(TAG)
    banks,sig,dev=records(log,cache_sha)
    assert digest(CACHE)==cache_sha
    old=Path('data/p30_pre24.pt')
    with patch.object(j,'Path',lambda path:CACHE if Path(path)==old else Path(path)):
        data,hashes=j.dataset(24)
    assert hashes==dict(prefix=cache_sha,ref=REF)
    m=assemble(banks,sig,p)
    if mode!='probe':
        assert probe['source']==m.names and probe['nonrouted']==sig
    if mode=='owner':
        assert shared['source']==m.names and shared['nonrouted']==sig
    ref=Path('summaries/dd5_joint12_shared_2001.json')
    assert digest(ref)=='e5eedcdd842b49502c7a109080ca2706cc9bdc5b0b2ce35cae3c7e23eb68b329'
    prior_fit=json.loads(ref.read_bytes())
    assert prior_fit['nonrouted']==sig and prior_fit['source']==m.names[4:]
    if mode=='probe':
        layer=m.layers[0]
        routed=layer.mlp.experts
        wrapper=routed.dp
        routed.dp=wrapper.base
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            comparison=compare(layer,m.t.step,*data['train'][0][:2])
        layer.zero_grad(set_to_none=True)
        routed.dp=wrapper
    original=j.evaluate
    def checked(model,examples,prior=None):
        result,routes=original(model,examples,prior)
        if prior is None:
            if mode!='probe':
                assert result['rows']==probe['initial']['rows']
            if mode=='owner':
                assert result['rows']==shared['initial']['rows']
            assert prior_fit['initial']['rows']==result['rows']
            refs={r['id']:r for r in dev}
            diffs=[r['nll_sum']-refs[r['id']]['nll'] for r in result['rows']]
            print('step0_nll_sum_diff',diffs,flush=True)
            if len(diffs)!=18 or not all(abs(x)<=1e-4 for x in diffs):
                raise ValueError('step zero')
        return result,routes
    with patch.object(j,'evaluate',checked):
        saved,out=j.fit(m,data,kind,dev,steps=2 if mode=='probe' else 720,interval=48,seed=2001)
    out.update(kind=kind,mode=mode,seed=2001,prefix_seed=2001,init_seed=2001,train_seed=2001,
               prefix_kind='shared',prefix_layers=list(range(24)),replaced_layers=list(range(24,40)),
               train_indices_sha=hashlib.sha256(bytes(out['train_indices'])).hexdigest(),
               selection='first minimum dev KL, interval 48, patience 3',dev_only=True,
               train_layers=list(range(24,40)),inputs=hashes,baseline=digest(log),files={},
               nonrouted=sig,profile='dd5',profile_sha=PROFILE,recipe_sha=BASE)
    if mode=='probe':
        assert len(out['train_indices'])==2 and len(out['grad'])==16
        assert all(set(g)=={'gate','up','down','coeff'} and all(0<x<float('inf') for x in g.values()) for g in out['grad'])
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for layer in m.layers for param in layer.mlp.experts.bank.parameters())
        out['second_grad']=[{name:float(param.grad.norm()) for name,param in layer.mlp.experts.bank.named_parameters()} for layer in m.layers]
        assert len(out['second_grad'])==16
        assert all(set(g)=={'gate','up','down','coeff'} and all(0<x<float('inf') for x in g.values()) for g in out['second_grad'])
        out['finite_second']=True
        out['equivalence_L24']=comparison
        out['peak']=torch.cuda.max_memory_allocated()
        print('peak',out['peak'],flush=True)
        assert out['peak']<14*2**30
        with dest.open('x') as f:
            json.dump(out,f,allow_nan=False)
        return
    with torch.no_grad():
        for layer,state in zip(m.layers,saved,strict=True):
            b=layer.mlp.experts.bank
            b.load_state_dict(state)
            ext=j.foreign(b)
            b.coeff[ext]=b.coeff[ext].roll(1)
        out['perm']=j.evaluate(m,data['dev'])[0]
    for i,state,meta in zip(range(24,40),saved,m.names,strict=True):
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
    parser.add_argument('mode',choices=['probe','shared','owner'])
    parser.add_argument('log',type=Path)
    parser.add_argument('cache_sha')
    args=parser.parse_args()
    from mosaic19.model19.teacher import hf
    from mosaic19.inference.attention import head_sliced
    torch.set_num_threads(1)
    torch.manual_seed(2001)
    with patch.object(hf,'eager_attention_forward',head_sliced):
        run(args.log,args.cache_sha,args.mode)
