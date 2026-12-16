"""Optional post-pilot 2x2 check for main effects of stage ordering."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .a_compare import compare
else:
    from a_compare import compare


def analyze(root):
    names = ['a_repeat', 'a_unique', 'a_repeat_swap', 'a_unique_swap']
    dirs = [root/(name+'_223') for name in names]
    results = [compare(folder,dirs[0]) for folder in dirs]
    c = results[0]['conditions']
    if (c['seed'], c['steps'], c['lr'], c['batch'], c['seq']) != (223,512,0.003,32,256):
        raise ValueError('wrong pilot budget')
    if [r['left']['name'] for r in results]!=names:
        raise ValueError('unexpected preset')
    def docs(folder):
        rows = map(json.loads,(folder/'metrics.jsonl').read_text(encoding='utf-8-sig').splitlines())
        return [row['docs'] for row in rows if row['event']=='dev'][-1]
    records = list(map(docs,dirs))
    lengths = np.array([d['n_tokens'] for d in records[0]])
    a,b,c1,d = np.array([[doc['nll_sum'] for doc in run] for run in records])
    effects = (a-b+c1-d)/2
    samples = np.random.default_rng(14007).integers(len(lengths),size=(10000,len(lengths)))
    bootstrap = effects[samples].sum(1)/lengths[samples].sum(1)
    delta = effects.sum()/lengths.sum()
    return dict(conditions=c, dev_tokens=int(lengths.sum()), dev_documents=len(lengths),
                ppl={name:r['left']['ppl'] for name,r in zip(names,results)},
                contrast_nats=delta, contrast_pct=100*math.expm1(delta),
                wins=int((effects<0).sum()),
                doc_ci95_pct=(100*np.expm1(np.quantile(bootstrap,[.025,.975]))).tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path)
    torch.set_num_threads(1)
    print(json.dumps(analyze(parser.parse_args().raw),indent=2,allow_nan=False))
