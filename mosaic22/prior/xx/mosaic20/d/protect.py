"""Spend savings from cheaper DP layers on dense 4 -> 5 upgrades, no dense 3."""
from pathlib import Path
import json
import hashlib
from .check_d6 import base


def plan(rows,uniform,adaptive):
    output = {i:min((bits,adaptive[i]),key=base) for i,bits in uniform.items()}
    saved = sum(base(uniform[i])-base(output[i]) for i in output)
    bits = [4]*40
    upgrades = []
    for r in rows:
        q4,q5 = (r['variants'][k] for k in ('dense4','dense5'))
        cost = q5['bytes']-q4['bytes']
        gain = sum((a-b)/c for a,b,c in zip(q4['sse'],q5['sse'],r['delta'],strict=True))
        upgrades.append((-gain/cost,cost,r['layer']))
    left = saved
    for score,cost,i in sorted(upgrades):
        if score<0 and cost<=left:
            bits[i] = 5
            left -= cost
    return output,bits,saved,left


def load(rows,uniform,path):
    adaptive = Path(path).with_name(Path(path).stem.split('_')[0]+'_dp_adaptive.json')
    raw = adaptive.read_bytes()
    result,bits,saved,left = plan(rows,uniform,json.loads(raw))
    return result,bits,dict(alt_sha=hashlib.sha256(raw).hexdigest(),saved=saved,left=left)


if __name__=='__main__':
    root=Path(__file__).parent
    _,*rows=map(json.loads,(root/'d_local.jsonl').read_text().splitlines())
    for b in (4,6):
        path=root/f'results/dp40/dp{b}_251666432.json'
        result,bits,meta=load(rows,json.loads(path.read_bytes()),path)
        print(b,meta,bits,sum(map(base,result.values())))
