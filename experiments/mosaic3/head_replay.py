"""Recreate FP32 linear heads on the original device, checking the full prediction vector."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import data

from train import code_hashes, fit, gather, make
from replay_rtx import records


def run(root,controls):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    start = time.time()
    print('pid',os.getpid(),flush=True)
    grouped = {}
    for r in records(controls,'logs'):
        if r['phase']=='test' and r['method']=='head' and r['shot']==20:
            grouped.setdefault(r['config']['id'],{})[r['task']] = r
    assert len(grouped)==100
    actual = code_hashes()
    output = []
    for key,group in sorted(grouped.items()):
        cfg = group[16]['config']
        assert cfg['tasks']==[16,17,18,19]
        assert actual==group[16]['code']
        x,y,ids = gather(root,cfg,'train')
        xq,yq,qids = gather(root,cfg,'test')
        torch.manual_seed(cfg['seed'])
        net = make(cfg,controls/'logs').cuda()
        train = fit(net,cfg,x,y,start+240)
        with torch.inference_mode():
            pred = net.eval()(xq).argmax(-1).byte().cpu().numpy()
            for i,task in enumerate(cfg['tasks']):
                old = group[task]
                assert old['support']['ids_hash']==data.idhash(ids[i])
                assert old['query']['ids_hash']==data.idhash(qids[i])
                h = hashlib.sha256(pred[i].tobytes()).hexdigest()
                output.append(dict(id=old['id'],head=net.head[i].tolist(),bias=net.bias[i,0].tolist(),
                                   pred_hash=h,match=h==old['pred_hash'],group_s=train['train_s']))
    count = sum(d['match'] for d in output)
    print(dict(matches=count,records=len(output),steps=sum(g[16]['steps'] for g in grouped.values()),
               start=start,end=time.time()),flush=True)
    return output


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('controls',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    values=run(args.data,args.controls)
    raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in values).encode()
    tmp=args.output.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(raw,mtime=0))
    tmp.replace(args.output)
