"""Build plans incrementally. Inference packs FP8 weights in bounded batches."""
import argparse
import json
from pathlib import Path
import torch
from .local import DPExperts, cost, calibrate, solve, load


def size(bits):
    if len(bits)!=256 or any(type(b)!=int or b not in (0,2,3,4,5,6) for b in bits):
        raise ValueError('Invalid DP plan')
    return sum(49152*cost(b)+int(b!=0) for b in bits)


@torch.no_grad()
def load_dp(root,layer_index,device='cuda',plan='summaries/dp6_251666432.json',batch=2):
    from mosaic19.inference.stream import real_chunks
    from mosaic19.model19 import BASE
    raw = json.loads(Path(plan).read_bytes()) if isinstance(plan,(str,Path)) else plan
    bits = raw[str(layer_index)]
    expected = size(bits)
    assert expected>0 and 1<=batch<=8
    chunks = real_chunks(root,f'{BASE}layers.{layer_index}.',device,batch=batch)
    model = DPExperts(chunks,bits)
    assert sum(t.nbytes for t in model.buffers())==expected
    return model


def save(path,key,value):
    data = json.loads(path.read_bytes()) if path.exists() else {}
    data[key] = value
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,sort_keys=True,separators=(',',':')),encoding='utf8')
    tmp.replace(path)


@torch.inference_mode()
def build(layer,budget,data,model,output,convert=False,extra=None):
    key = str(layer)
    name = f'L{layer:02}'
    if convert:
        rec = json.loads((data/f'control_{name}_{budget}.json').read_bytes())
        assert rec['budget']==budget
        sha = rec['train_sha']
        candidates = {tag:rec['rows'][tag]['bits'] for tag in ('dp6','dp4')}
    else:
        from mosaic19.model19 import load_experts
        train,_,sha = load(data/f'{name}_train.pt')
        weights = load_experts(str(model),layer)
        losses = calibrate(weights,train)
        candidates = dict(solve(losses,budget))
        if extra:
            stem,quota = extra
            write(output,key,sha,quota,dict(solve(losses,quota)),stem)
    write(output,key,sha,budget,candidates,str(budget))


def write(output,key,sha,budget,candidates,stem):
    meta = dict(train_sha=sha,budget=budget)
    for tag in ('dp6','dp4'):
        bits = candidates[tag]
        meta[tag] = size(bits)
        assert 0<meta[tag]<=budget
        save(output/f'{tag}_{stem}.json',key,bits)
    save(output/f'dp_source_{stem}.json',key,meta)
    print(key,meta,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers',type=int,nargs='+',required=True)
    parser.add_argument('--budget',type=int,default=251666432)
    parser.add_argument('--model',type=Path,default=Path('E:/MosaicXIX/model'))
    parser.add_argument('--data',type=Path,default=Path('data/mixed'))
    parser.add_argument('--output',type=Path,default=Path('summaries'))
    parser.add_argument('--convert',action='store_true')
    parser.add_argument('--budgets',type=Path)
    args = parser.parse_args()
    if args.budgets:
        quotas = json.loads(args.budgets.read_bytes())
        assert not args.convert and len(quotas)==40 and all(type(b)==int and b>0 for b in quotas)
        assert sum(quotas)==40*args.budget and args.budgets.stem!=str(args.budget)
    torch.set_num_threads(1)
    for i in args.layers:
        build(i,args.budget,args.data,args.model,args.output,args.convert,
              (args.budgets.stem,quotas[i]) if args.budgets else None)


@torch.no_grad()
def load_hybrid(root,layer_index,checkpoint,device='cuda',batch=4):
    """A v3 checkpoint: stream only the DP path, cast the small bank on CPU."""
    from mosaic20.a.bank import Bank
    from mosaic20.a.hybrid import Hybrid
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    bits = state.pop('bits')
    if set(state)=={'bias'}:
        from mosaic20.a.offset import Offset
        bank = Offset(state['bias'])
    else:
        bank = Bank(**state).bfloat16()
    dp = load_dp(root,layer_index,device,{str(layer_index):bits},batch)
    return Hybrid(dp,bank.to(device)).eval().requires_grad_(False)


@torch.no_grad()
def factory(change,i,source):
    """Packed teacher replacement from a plan written by stream.write."""
    key = str(i)
    tag = change.get('control','dp6')
    stem = change['stem']
    root = Path(change.get('directory','summaries'))
    info = json.loads((root/f'dp_source_{stem}.json').read_bytes())[key]
    bits = json.loads((root/f'{tag}_{stem}.json').read_bytes())[key]
    assert tag in ('dp4','dp6') and max(bits)<=int(tag[-1])
    assert size(bits)==info[tag]<=info['budget']
    if 'train_sha' in change:
        assert change['train_sha']==info['train_sha']
    gu,d = source.gate_up_proj,source.down_proj
    assert gu.shape==(256,1024,2048) and d.shape==(256,2048,512)
    assert gu.dtype==d.dtype==torch.bfloat16
    model = DPExperts(zip(gu.split(8),d.split(8)),bits)
    assert sum(t.nbytes for t in model.buffers())==size(bits)
    return model
