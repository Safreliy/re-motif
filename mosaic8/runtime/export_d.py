"""Restore the selected D seed 17 mask from Git, export once, and use without original weights."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

from mosaic8.inference.artifact import export_model, load_compact, read_model, sha256
from mosaic8.inference.compact import encode

MASK = Path('mosaic8/inference/results/d8b/s17.L48/adaptivekd-43.75.mask.pt')
MASK_SHA = '7979fda7b12cf3374488e97e25de1208c8a353aaa3c84491014aec4f046c7446'
SOURCE_SHA = 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38'
QUESTIONS = ['Как создать домен?', 'How does inflation affect bond prices?']


def batch(tok,texts):
    return tok(texts,return_tensors='pt',truncation=True,max_length=96,padding=True).to('cuda')


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['build','run'])
    p.add_argument('--model',type=Path)
    p.add_argument('--bundle',type=Path,default=Path('bundle'))
    p.add_argument('--query',action='append')
    p.add_argument('--vectors',type=Path)
    args=p.parse_args()
    directory=args.bundle
    path=directory/'bias.pt'
    meta=directory/'export.json'
    if args.mode=='build':
        if not args.model or sha256(args.model/'pytorch_model.bin')!=SOURCE_SHA:
            raise ValueError('expected the original BGE-M3 checkpoint')
        if sha256(MASK)!=MASK_SHA:
            raise ValueError('incorrect s17 mask')
        directory.mkdir(parents=True,exist_ok=False)
        tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        tok.save_pretrained(directory/'tokenizer')
        model=AutoModel.from_pretrained(args.model,local_files_only=True,weights_only=True,
                                         dtype=torch.float16,attn_implementation='sdpa').eval().cuda()
        load_compact(model,MASK)
        info=export_model(model,path,dict(batch(tok,QUESTIONS)))
        info.update(source_sha256=SOURCE_SHA,mask_sha256=MASK_SHA)
        meta.write_text(json.dumps(info,indent=2),encoding='utf8')
        print(info)
        return
    info=json.loads(meta.read_text(encoding='utf8'))
    if sha256(path)!=info['sha256']:
        raise ValueError('changed standalone export')
    tok=AutoTokenizer.from_pretrained(directory/'tokenizer',local_files_only=True)
    model=read_model(path)
    texts=args.query or QUESTIONS
    y=encode(model,batch(tok,texts))
    if args.vectors:
        import numpy as np
        np.save(args.vectors,y.cpu().numpy())
    print(json.dumps(dict(shape=list(y.shape),norms=y.norm(dim=1).tolist(),sha256=info['sha256'])))


if __name__=='__main__':
    main()
