"""Reload the exported D model and tokenizer only; compare full development rankings."""
from argparse import Namespace
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from mosaic8.inference.artifact import read_model,sha256
from mosaic8.inference.fast import fuse_qkv
from mosaic8.inference.run import fixed_eval


@torch.no_grad()
def main():
    source=Path('ddeploy_models/bias.pt')
    reference=json.loads(Path('ddeploy/bias.json').read_text(encoding='utf8'))
    if sha256(source)!=reference['export']['sha256']:
        raise ValueError('mismatched D export')
    tok_path=Path('ab/b/switch/deploy')
    tok=AutoTokenizer.from_pretrained(tok_path,local_files_only=True)
    model=fuse_qkv(read_model(source))
    out=Path('standalone_dev')
    out.mkdir(exist_ok=False)
    args=Namespace(eval=[(f'data/{d}/dev.jsonl',f'cache/{d}/docs.npy') for d in ('pg','fiqa')],
                   stress=False,graph=True,batch=32,out=out)
    observed=fixed_eval(model,tok,args,'standalone')
    summary=dict(checkpoint=source.as_posix(),sha256=sha256(source),tokenizer=tok_path.as_posix(),
                 fixed=observed,matched=observed==reference['fixed'])
    (out/'result.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    if not summary['matched']:
        raise ValueError('different ranking or metric for standalone model')
    print('Full development ranks identical in both domains')


if __name__=='__main__':
    main()
