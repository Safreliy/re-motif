"""Selection for network pilot. Criteria fixed on board #5002 before seeing L20."""
import argparse
import json
import statistics
from pathlib import Path
from .analyze import FP8
from .ablation import summary


def choose(root):
    rows={}
    pilot_docs=None
    for layer in (0,3,20,37):
        inputs=None
        for k,q in ((176,131),(192,80)):
            name=f'L{layer:02}_K{k}_S2_R0_all_q4x{q}'
            path=root/f'bank_{name}.json'
            log=json.loads(path.read_text(encoding='utf8'))
            if max(log['bytes'],sum(log['payload'].values()))*3>FP8:
                raise ValueError(f'over budget {name}')
            if inputs is not None and log['inputs']!=inputs:
                raise ValueError(f'inconsistent observations {name}')
            inputs=log['inputs']
            docs=[inputs[key]['docs'] for key in ('train','calibration','dev')]
            if list(map(len,docs))!=[8,4,4] or (pilot_docs and docs!=pilot_docs):
                raise ValueError(f'inconsistent pilot documents {name}')
            pilot_docs=docs
            options=dict(k=k,q4=q,layer=layer,s=2,seed=1901,steps=128,batch=128,lr=.003)
            if any(log['args'][key]!=value for key,value in options.items()):
                raise ValueError(f'inconsistent training {name}')
            rows.setdefault(k,[]).append(dict(summary(log),serialized=log['bytes']))
    scores={k:statistics.geometric_mean([v['sparse_trained'] for v in values])
            for k,values in rows.items()}
    return dict(scores=scores,winner=min(scores,key=scores.get),layers=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    print(json.dumps(choose(p.parse_args().root),indent=2))
