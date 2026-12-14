"""Change only the total steps passed to the original frozen fit_source."""
from pathlib import Path
import json
import torch
import graph
import graph_fold as fold
import search


def streams(tasks,seed,length):
    # Reconstruct the exact local generator used in search._train, outside its timer.
    device=tasks[0][0].device
    lengths=torch.tensor([len(t[0]) for t in tasks],device=device)
    def indices(key,steps):
        g=torch.Generator(device=device).manual_seed(key)
        ix=(torch.rand(steps,len(tasks),64,generator=g,device=device)*lengths[:,None]).long()
        ix+=(lengths.cumsum(0)-lengths)[:,None]
        return ix
    out=[]
    for phase in range(3):
        key=seed*100000+phase*1000+700
        ix=indices(key,length)
        long=indices(key,500)
        out.append(dict(seed=key,sha256=fold.table_sha(ix),prefix20_sha=fold.table_sha(ix[:20]),
                        prefix100_sha=fold.table_sha(ix[:100]) if length>=100 else None,
                        prefix_matches_500=torch.equal(ix,long[:length])))
    return out


def train(folder,block,seed,mode,grow,tasks,plan,steps):
    b=block['block']
    index=10*b+2*seed+int(grow)
    donors=block['donors']
    cfg=dict(mode=mode,grow=grow,steps=steps,batch=64,population=16,pack=8)
    row=dict(method='fold_source',block=b,seed=seed,config=cfg,donors=donors,
             recipients=block['recipients'],plan_sha=fold.EXPECTED,lr=.005,
             data_sha={t:{k:plan['tasks'][t]['sha256'][k] for k in ('fit','hold')} for t in donors})
    previous=fold.saved(folder,index,row)
    if previous:
        return previous
    row['streams']=streams(tasks,seed,steps//3)
    torch.cuda.reset_peak_memory_stats()
    row['start']=fold.time.time()
    start=fold.clock()
    with torch.enable_grad():
        lib,w,history=search.fit_source(tasks,seed,tasks[0][0].device,**cfg)
    elapsed=fold.clock()-start
    assert torch.isfinite(w).all()
    graph.validate(lib,w)
    for phase in history:
        assert len(phase['baseline'])==8
        if grow:
            for child in phase['proposals']:
                index_local=child['source_task']
                assert 0<=index_local<8
                child['donor']=donors[index_local]
    row.update(log=history,table_sha=fold.table_sha(w),lib_sha=fold.hash_rows(lib),
               seconds=elapsed,model_time_s=elapsed,end=fold.time.time(),
               peak_bytes=torch.cuda.max_memory_allocated())
    return fold.save(folder,index,dict(lib=lib,w=w.cpu()),row)


def verify(original,replay):
    for i in range(650):
        old,new=[json.loads((p/f'{i:05}.json').read_bytes()) for p in (original,replay)]
        fields=['seed','method','block','table_sha','plan_sha']
        if i<50:
            fields.extend(['config','data_sha','donors','recipients','log'])
            lib=torch.load(old['checkpoint'],map_location='cpu',weights_only=True)['lib']
            assert fold.hash_rows(lib)==new['lib_sha']
        else:
            fields.extend(['task','mode','support','k','query_sha','support_sha','adapt_seed','pred','correct'])
            for key in ('correct','winner'):
                assert old['log'][key]==new['log'][key],(i,key)
        for field in fields:
            assert old[field]==new[field],(i,field)


def run(bank,manifest,take,config):
    root=Path(config['root'])
    mode=config['mode']
    steps=config['steps']
    assert steps in (60,300,1500)
    control='zc0' if mode=='dag' else 'zc3'
    if steps!=300:
        assert Path(control+'.done').exists()
        assert json.loads((Path(control)/'prefix.json').read_bytes())['verified']==650
    # Reuse the complete donor/recipient iteration and frozen adaptation implementation.
    original=fold.fit
    try:
        fold.fit=lambda *args:train(*args,steps)
        result=fold.run(bank,manifest,take,config)
    finally:
        fold.fit=original
    if steps==300:
        verify(Path('z40' if mode=='dag' else 'z41'),root)
        result['verified']=650
    return result
