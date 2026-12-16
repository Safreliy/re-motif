"""Rebuild a fresh model from each selected final checkpoint and re-score dev."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src' if (ROOT/'src').is_dir() else ROOT))
from freeze import record
from train import Config, Model, evaluate


def check(root,data,run_id):
    path=root/run_id
    digest=hashlib.sha256((data/'data.json').read_bytes()).hexdigest()
    info=record(root,run_id,digest)
    state=torch.load(path/'last.pt',map_location='cpu',weights_only=True)
    cfg=state['config']
    mc=Config(**dict(cfg['model'],seed=cfg['seed']))
    model=Model(mc)
    model.load_state_dict(state['model'],strict=True)
    model.to('cuda')
    del state
    before=[r for r in map(json.loads,(path/'metrics.jsonl').read_text().splitlines())
            if r['event']=='dev'][-1]
    actual=evaluate(model,data,'dev',cfg['batch'],cfg.get('seq',mc.seq),
                    'cuda',cfg.get('bf16',True))
    if [(d['id'],d['n_tokens']) for d in actual['docs']]!=[(d['id'],d['n_tokens']) for d in before['docs']]:
        raise ValueError(run_id)
    error=max(abs(a['nll_sum']-b['nll_sum']) for a,b in zip(actual['docs'],before['docs']))
    info.update(epoch=time.time(),bytes=(path/'last.pt').stat().st_size,
                dev_before=before['ppl'],dev_after=actual['ppl'],max_doc_delta_nll=error,
                exact=before['docs']==actual['docs'],restored=actual)
    return info


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('raw'))
    parser.add_argument('--data',type=Path,default=Path('D:/MosaicXIII/data'))
    parser.add_argument('runs',nargs='+')
    args=parser.parse_args()
    for name in args.runs:
        row=check(args.root,args.data,name)
        out=args.root/name/'restored.json'
        with out.open('x') as f:
            json.dump(row,f,indent=2,allow_nan=False)
        print(name,row['checkpoint_sha256'],row['dev_before'],row['dev_after'],row['exact'])
