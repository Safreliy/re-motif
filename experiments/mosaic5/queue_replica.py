"""Fresh-process support-only reproduction using the frozen source and adapt functions."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
import trainer
import data


def read_train(path,domain):
    # The whole compressed archive is hashed. Only training members are decoded into arrays.
    assert trainer.sha(path)==data.SHA[domain]
    members=['train.bin'] if domain=='c100' else [f'data_batch_{i}.bin' for i in range(1,6)]
    prefix=2 if domain=='c100' else 1
    arrays={}
    with tarfile.open(path,mode='r|gz') as tar:
        for item in tar:
            name=Path(item.name).name
            if name in members:
                buf=tar.extractfile(item).read()
                arrays[name]=np.frombuffer(buf,np.uint8).reshape(-1,3072+prefix)[:,prefix:].reshape(-1,3,32,32).copy()
            if len(arrays)==len(members):
                break
    values=np.concatenate([arrays[k] for k in members])
    assert values.shape==(50000,3,32,32)
    return {'train':torch.as_tensor(values,device='cuda').float().sub_(127.5).div_(127.5)}


def reproduce(j,bank,tasks,out):
    src=j['method']=='source'
    if src:
        seed=j['bank']
    else:
        assert j['k']==100 and j['method'] in ('static','frequency','local_static','local_frequency')
        task=tasks[j['task']]
        rows=[r[:100] for r in task['support'][str(j['support'])]]
        x,y,ids=trainer.take(bank,task,rows)
        seed=data.adapt_seed(j['task'],j['bank'],j['support'])
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.time()
    if src:
        state,log=trainer.source(j,bank,tasks)
    else:
        state,model,log=trainer.adapt(j,x,y,len(rows),seed)
        log['route_history_sha']=hashlib.sha256(log.pop('_history').tobytes()).hexdigest()
        log['support_sha']=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()
        log['final_sha']=trainer.module_sha(model)
        log['source_sha']=trainer.sha(j['source'])
    torch.cuda.synchronize()
    elapsed=time.time()-start
    log['hard_id_sha']=hashlib.sha256(np.asarray(state['hard']['ids'],dtype='uint8').tobytes()).hexdigest()
    log['final_head_sha']=hashlib.sha256(b''.join(state['state'][k].detach().cpu().contiguous().numpy().tobytes() for k in ('head.weight','head.bias'))).hexdigest()
    log['routes_sha']=trainer.tensor_sha(state['state']['routes'])
    dest=out/(j['id']+'.pt')
    tmp=out/(j['id']+'.tmp.pt')
    torch.save(state,tmp)
    tmp.replace(dest)
    log.update(fit_s=elapsed,seconds=time.time()-start,pt_sha=trainer.sha(dest),
               peak_bytes=torch.cuda.max_memory_allocated(),start=start,end=time.time())
    trainer.save(dest.with_suffix('.json'),dict(j,**log))
    print(j['id'],elapsed,log['map_sha'],flush=True)


def main(p):
    paths={d:f.resolve() for d,f in [('c100',trainer.A100),('c10',trainer.A10)]}
    name=p.stem
    plan=json.loads(p.read_bytes())
    base=Path(__file__).resolve().parent
    os.chdir(base)
    assert not Path('test.json').exists()
    assert Path(trainer.__file__).resolve().parent==base
    assert trainer.sha('splits.json')==plan['splits']
    for fn,h in plan['files'].items():
        assert trainer.sha(fn)==h,fn
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)
    tasks=json.loads(Path('splits.json').read_bytes())['tasks']
    jobs=plan['replicate']
    bank={domain:read_train(paths[domain],domain) for domain in ('c100','c10')
          if domain=='c100' or any(j.get('task')=='c10all' for j in jobs)}
    out=base/name
    out.mkdir(exist_ok=True)
    trainer.save(out/'environment.json',dict(files=plan['files'],torch=str(torch.__version__),
                 cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),inputs=list(bank),
                 deterministic=torch.are_deterministic_algorithms_enabled(),cublas=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    for j in jobs:
        f=out/(j['id']+'.json')
        if f.exists():
            assert trainer.sha(f.with_suffix('.pt'))==json.loads(f.read_bytes())['pt_sha']
            continue
        reproduce(j,bank,tasks,out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
