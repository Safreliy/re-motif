"""DP6 support and actual packed checkpoint. No dev metrics enter allocation."""
import json
from pathlib import Path
import torch
from mosaic19.controls.packed_dp import pack, unpack


def plan(bits):
    if len(bits)!=256 or set(bits)-{0,2,3,4,5,6}:
        raise ValueError('invalid DP plan')
    centers=[]
    ranges=[]
    for q in (6,5,4,3,2):
        start=len(centers)
        centers.extend(i for i,b in enumerate(bits) if b==q)
        if len(centers)>start:
            ranges.append((start,len(centers),q))
    payload=sum((hi-lo)*(q*393216+49152) for lo,hi,q in ranges)
    return dict(centers=centers,ranges=ranges,weight_bytes=payload)


def read_plan(layer,root=Path('summaries'),full=False):
    suffix='' if full else '_pilot'
    path=root/f'controls_L{layer:02}_allocate{suffix}_dev.jsonl'
    with path.open(encoding='utf8') as f:
        row,=[r for r in map(json.loads,f) if r['method']=='dp6']
    result=plan(row['bits'])
    if row['layer']!=layer or result['weight_bytes']+256!=row['bytes']:
        raise ValueError('inconsistent DP6 allocation')
    return dict(result,calibration_sha256=row['calibration_sha256'],tokens=row['calibration_n'])


def encode(b,layout):
    state={n:b[n] for n in ('ids','coef','gain')}
    for name in ('gate','up','down'):
        for lo,hi,q in layout['ranges']:
            blocks=[pack(w,q) for w in b[name][lo:hi].split(4)]
            state[f'{name}_q{q}']=torch.cat([d for d,_ in blocks])
            state[f'{name}_s{q}']=torch.cat([s for _,s in blocks])
    return state


def decode(state):
    b={n:state[n] for n in ('ids','coef','gain')}
    for name in ('gate','up','down'):
        parts=[]
        for q in (6,5,4,3,2):
            if f'{name}_q{q}' in state:
                data=state[f'{name}_q{q}']
                scale=state[f'{name}_s{q}']
                for d,s in zip(data.split(4),scale.split(4)):
                    parts.append(unpack(d,s,q))
        b[name]=torch.cat(parts)
    return b


def calibration_plan(layer,root=Path('summaries')):
    """Read calibration-only inputs. Reject divergent plans between DP6 and B7."""
    ref=json.loads((root/'dp_calibration.json').read_text(encoding='utf8'))[str(layer)]
    bits=json.loads((root/'dp_plan.json').read_text(encoding='utf8'))[str(layer)]
    if bits!=ref['bits'] or ref['n']!=1024 or sorted(map(str,ref['docs']))!=list(map(str,range(200000,200004))):
        raise ValueError('DP6 plan or pilot mismatch')
    result=plan(bits)
    if result['weight_bytes']+len(result['centers'])!=ref['payload']:
        raise ValueError('DP6 calibration payload mismatch')
    return dict(result,calibration_sha256=ref['calibration_sha256'],tokens=ref['n'])
