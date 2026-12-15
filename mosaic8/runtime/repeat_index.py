"""Freshly encode both ordered corpora, and compare vectors and dev page rankings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mosaic8.search.evaluate import read, evaluate
from .encode import encode, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',default='../bge-m3')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    model = AutoModel.from_pretrained(args.model,local_files_only=True,weights_only=True,
                                      dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    summary = {}
    for d in ('pg','fiqa'):
        docs,queries = [read(Path('data')/d/file) for file in ('docs.jsonl','dev.jsonl')]
        fresh = args.out/d
        cached = Path('cache')/d
        comparison = summary[d] = {}
        for split,rows in [('dev',queries),('docs',docs)]:
            encode(model,tokenizer,d,split,rows,fresh)
            paths = [folder/(split+'.npy') for folder in (cached,fresh)]
            a,b = [np.load(path,mmap_mode='r') for path in paths]
            if a.shape != b.shape or a.shape != (len(rows),1024):
                raise ValueError('shape mismatch')
            delta = max(float(np.max(np.abs(a[i:i+1024]-b[i:i+1024]))) for i in range(0,len(rows),1024))
            comparison[split] = dict(original=sha(paths[0]),fresh=sha(paths[1]),max_abs=delta)
        for name,folder in [('original',cached),('fresh',fresh)]:
            ranks = fresh/(name+'.jsonl')
            result = evaluate(docs,queries,np.load(folder/'docs.npy'),np.load(folder/'dev.npy'),ranks)
            comparison[name] = dict(metrics=result,ranks_sha256=sha(ranks))
        comparison['matched'] = (comparison['fresh']==comparison['original'] and
            all(comparison[k]['original']==comparison[k]['fresh'] for k in ('docs','dev')))
        print(d,comparison)
    (args.out/'checks.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    if not all(c['matched'] for c in summary.values()):
        raise ValueError('index or ranking changed')


if __name__=='__main__':
    main()
