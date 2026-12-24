"""Evaluate the prespecified cal-only checks in RESIDUAL.md."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median,mean
from .ledger import FROZEN,require


def summarize(data):
    require(data['cal_sha']==FROZEN['cal_sha'],'unexpected cal')
    require(data['code']==sha256(Path(__file__).with_name('probe.py').read_bytes()).hexdigest(),'probe SHA')
    layers=data['layers']
    require(len(layers)==data['config']['layers']==len(data['global_vs_peers']),'layer count')
    require(len(data['base'])==data['docs'],'docs')
    neg=[r['layer'] for r in layers if r['cosine']<0]
    shared=[i for i,c in enumerate(data['global_vs_peers']) if c<0]
    ratio=[median(r['rms_input_raw_target'][j][1]/r['rms_input_raw_target'][j][2]
                  for r in layers) for j in (0,1)]
    changes=data['changes']
    for value in changes.values():
        require(len(value['docs'])==data['docs'],'probe docs')
        require(abs(mean(value['docs'])-value['mean'])<2.e-6,'mean delta')
    def avg(key):
        return mean(changes[key]['docs'])
    effects=[a-b+c for a,b,c in zip(*(changes[k]['docs'] for k in
                           ('drop_a','drop_both_and_a','drop_both')))]
    gain=sum(sum(r['gain_grad']) for r in layers)
    skip=sum(sum(r['skip_grad']) for r in layers)
    flags=dict(depth_conflict=2*len(neg)>=len(layers),layer_conflict=2*len(shared)>=len(layers),
               weak_rms=ratio[1]<ratio[0]*.5,
               weak_second=avg('drop_both')>0 and avg('drop_second')<avg('drop_both')*.25,
               antagonism=mean(effects)<0)
    return dict(link=data['config']['link'],weights=data['weights'],nll=mean(data['base']),
                flags=flags,rms_ratios=ratio,negative_depth=neg,negative_layers=shared,
                median_cos_depth=median(r['cosine'] for r in layers),
                median_cos_layer=median(data['global_vs_peers']),
                delta_tree=avg('drop_both'),delta_second=avg('drop_second'),
                delta_a=avg('drop_a'),delta_a_without_tree=avg('drop_both_and_a')-avg('drop_both'),
                interaction=mean(effects),negative_docs=sum(v<0 for v in effects),
                n_docs=len(effects),gain_grad=gain,skip_grad=skip,
                gain_secant=(avg('stronger')-avg('weaker'))/.1,
                skip_secant=(avg('positive')-avg('negative'))/.1)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--weights',help='optional expected checkpoint SHA for a single probe')
    a=p.parse_args()
    for path in a.paths:
        r=summarize(json.loads(path.read_text()))
        if a.weights:
            require(r['weights']==a.weights,'checkpoint SHA')
        print(json.dumps(r,allow_nan=False))
