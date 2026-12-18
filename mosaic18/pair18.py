"""Read-only benchmark of a frozen pair. stdout JSONL only."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from .bench18 import (batch_at, build_model, clean, emit, inference, optimizer,
                      sha, training, validate)


def metadata(folder):
    result = json.loads((folder/'result.json').read_text(encoding='utf8'))
    path = folder/'weights.pt'
    digest = sha(path)
    if digest != result['sha256']:
        raise ValueError(f'{folder.name}: SHA mismatch')
    return dict(run=folder.name, variant=result['variant'], seed=result['seed'],
                sha256=digest, train_sha=result['files']['train.bin'])


def benchmark(folders, info, data):
    torch.set_num_threads(1)
    models = []
    for folder, rec in zip(folders, info):
        model = build_model(rec['variant'],rec['seed'])
        state = torch.load(folder/'weights.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state,strict=True)
        models.append(model)
        del state
    train = torch.tensor(np.fromfile(data/'train.bin','<u2',count=8192*16+1)
                         .astype('int32'),device='cuda')
    batches = [batch_at(train,i+1,16,512) for i in range(16)]
    torch.use_deterministic_algorithms(True)
    eligible = True
    for model, rec in zip(models,info):
        for amp in (False,True):
            clean()
            check = batches if amp else [(x[:2],y[:2]) for x,y in batches[:4]]
            result = validate(lambda: copy.deepcopy(model).cuda(),check,amp,optimizer)
            emit(**rec,check='bf16' if amp else 'fp32',**result)
            eligible &= result['passed']
    for mode in ('train','prefill','decode'):
        for b in (16,1):
            # ABBA across architectures. Keep replay and eager on the same kernels.
            paths = ['det_eager','det_graph'] if eligible else ['det_eager']
            if mode == 'train':
                paths.insert(0,'ordinary')
            for path in paths:
                graph = path=='det_graph'
                torch.use_deterministic_algorithms(path!='ordinary')
                for block, i in enumerate((0,1,1,0)):
                    clean()
                    model = copy.deepcopy(models[i]).cuda()
                    if mode=='train':
                        result = training(model, [(x[:b],y[:b]) for x,y in batches],graph)
                    else:
                        result = inference(model,batches[0][0][:b],graph,mode=='decode')
                    emit(**info[i],mode=mode,path=path,batch=b,block=block,
                         graph=graph,views=False,**result)
                    del model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dense',type=Path)
    p.add_argument('bank',type=Path)
    p.add_argument('--data',type=Path,default=Path(r'D:\MosaicXV\extended'))
    args = p.parse_args()
    folders = [args.dense,args.bank]
    start = time.perf_counter()
    info = list(map(metadata,folders))
    if (info[0]['variant']!='narrow' or info[1]['variant']=='narrow'
            or info[0]['seed']!=info[1]['seed'] or info[0]['train_sha']!=info[1]['train_sha']):
        raise ValueError('unpaired checkpoints')
    emit(before=info,gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    try:
        benchmark(folders,info,args.data)
    finally:
        after = list(map(metadata,folders))
        emit(after=after,unchanged=info==after,wall_s=time.perf_counter()-start)
        if info != after:
            raise ValueError('checkpoint metadata changed')


if __name__=='__main__':
    main()
