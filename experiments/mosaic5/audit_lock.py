"""Independent b50 reconstruction and preflight of q01. Reads no query predictions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from audit_confirm_plan import verify
from audit_factory import generations
from audit_splits import ROOT, require

V = "trainer controls data growth growth_placement model model_controls model_window model_search queue_runner telemetry_check".split()
IV = "gpu_graph graph graph_modes library search".split()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def file_path(root, name, code=None):
    if name.startswith('h01/'):
        return ROOT/'docs/mosaic4/raw'/name
    if name.endswith('.py'):
        if name[:-3] in IV:
            return ROOT/'experiments/mosaic4'/name
        return (code or ROOT/'experiments/mosaic5')/name
    return root/name


def read(path):
    return json.loads(path.read_bytes())


def raw_state(state):
    def tensor_sha(t):
        return sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
    return sha256(json.dumps([(k,tensor_sha(v)) for k,v in state.items()]).encode()).hexdigest()


def verify_checkpoint(path, row):
    require(digest(path)==row['pt_sha'],path)
    pt=torch.load(path,map_location="cpu",weights_only=True)
    s, m = pt['state'],pt['hard']
    require(raw_state(s)==row['final_sha'], 'state digest')
    require(sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()==row['map_sha'],'map digest')
    cfg=pt['config']
    require(cfg==dict(classes=5,width=64,tasks=10,skip=False,unit=False,pyramid=True,
                      growth=row['growth'],spatial=row['spatial']), 'source config')
    require(m['defs']==row['lineage'][-1]['definitions'], 'final definitions')
    routes=s['routes'][...,:16+sum(map(len,m['defs']))]
    require(routes.shape[:-1]==(10,6,64,4) and routes.argmax(-1).tolist()==m['ids'],'source routes')
    require(s['bank.patch.0.weight'].shape==(64,3,2,2),'RGB patch')
    require(all(torch.isfinite(t).all() for t in s.values()),'nonfinite state')
    require(all(t.dtype in (torch.float32,torch.int64) for t in s.values()),'precision')
    require(row['images']==960000 and row['new_images']==320*(3000-row['first_step']),'budget')
    require([r['step'] for r in row['history']]==list(range(100,3001,100)),'history')
    require(all(g['cuda_rng'][0]==g['cuda_rng'][1] for g in row['lineage']),'factory RNG')
    return pt


def repeat(root, row, src):
    i=row['bank']
    earlier=root/('a22' if row['spatial'] else 'b10')/(row['id'].rsplit('_',1)[0]+str(i)+'.pt')
    old=read(earlier.with_suffix('.json'))
    prior=verify_checkpoint(earlier,old)
    require(src['config']==prior['config'] and src['hard']==prior['hard'], 'map replay')
    require(src['state'].keys()==prior['state'].keys() and
            all(torch.equal(val,prior['state'][k]) for k,val in src['state'].items()), 'weight replay')
    for key in ('head_sha','sampled_sha','aug_sha','final_sha','map_sha'):
        require(old[key]==row[key],key)
    for key,ignored in [('history','time'), ('lineage','seconds')]:
        def drop(j):
            return [{k:v for k,v in r.items() if k!=ignored} for r in j[key]]
        require(drop(old)==drop(row), 'replay '+key)
    return str(earlier.relative_to(root))


def early(root):
    jobs=read(root/'b50.plan')['jobs']
    checked={}
    for j in jobs:
        if j['bank']>=3:
            continue
        path=root/'b50'/(j['id']+'.pt')
        row=read(path.with_suffix('.json'))
        require(row['first_step']==0 and all(row[k]==v for k,v in j.items()), j['id'])
        src=verify_checkpoint(path,row)
        checked[j['id']]=repeat(root,row,src)
    require(len(checked)==12,'early repeats')
    return checked


def audit(root,code=None):
    torch.set_num_threads(1)
    result=verify(root/'b50.plan',root/'q01.plan')
    jobs=read(root/'b50.plan')['jobs']
    lock=read(root/'b50.lock.json')
    q=read(root/'q01.plan')
    env=read(root/'b50.env.json')
    require(env['deterministic'] and env['cudnn_deterministic'] and not any(env['tf32'])
            and env['cublas']==':4096:8','source execution')
    expected={name+'.py' for name in V+IV}|{f'h01/{i:05d}.pt' for i in range(10)}
    expected.update('b50/'+j['id']+'.pt' for j in jobs)
    require(set(lock)==expected, 'sealed inventory')
    require(q['expected_sha']=={k:v for k,v in lock.items() if not k.startswith('h01/')},'q01 lock')
    for name,h in lock.items():
        require(digest(file_path(root,name,code))==h, 'hash '+name)
        if name.endswith('.py'):
            require(env['files'][name]==h,'source code changed '+name)
        if name.startswith('h01/'):
            index=int(Path(name).stem)
            iv=read(file_path(root,name).with_suffix('.json'))
            require(iv['seed']==index//2 and
                    iv['config']==dict(mode='dag',grow=bool(index%2),steps=300,
                                       population=16,batch=64,pack=8), 'IV seed or budget')
    streams={}
    trials={}
    repeats={}
    for job in jobs:
        tag=job['id']
        path=root/'b50'/(tag+'.pt')
        record=read(path.with_suffix('.json'))
        require(all(record[k]==v for k,v in job.items()),tag)
        require(record['first_step']==0,'unexpected b50 resume')
        src=verify_checkpoint(path,record)
        trials[tag]=generations(record['lineage'])
        i=job['bank']
        sig=tuple(record[k] for k in ['head_sha','sampled_sha','aug_sha'])
        require(streams.setdefault(i,sig)==sig,tag+' pairing')
        if i<3:
            repeats[tag]=repeat(root,record,src)
    require(len(set(streams.values()))==5 and len(repeats)==12,'seed replication')
    result.update(lock=digest(root/'b50.lock.json'),query_plan=digest(root/'q01.plan'),
                  source_plan=digest(root/'b50.plan'),repeats=repeats,streams=streams,
                  generation_audit=trials,numeric={k:v for k,v in env.items() if k!='files'})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--code',type=Path)
    p.add_argument('--early',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(early(args.root) if args.early else audit(args.root,args.code),indent=2,allow_nan=False))
