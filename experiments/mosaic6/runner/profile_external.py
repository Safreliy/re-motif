"""Development-only forecast for a large ten-class query. No official labels."""
import trainer as tr
from trainer import tasks, protocol, torch, Path, json, sys, save, environment
original=protocol.ids

def combined(tasks,task,k,seed,phase='support'):
    assert task=='profile' and phase=='support'
    return sum((original(tasks,t,k,seed,phase) for t in ('c10','c11')),[])

def hold(task,phase):
    assert phase=='hold' and task=='profile'
    rows=[(r*7)[:1000] for t in ('c10','c11') for r in tasks[t]['hold']]
    return tr.subset(task,rows)

if __name__=='__main__':
    plan=Path(sys.argv[1])
    environment(plan)
    protocol.ids=combined
    protocol.adapt_seed=lambda task,seed: seed*101000+21
    tr.query=hold
    reports=[]
    for seed in (0,1):
        for k in (20,100):
            for inner in ('identity','silu'):
                job=dict(task='profile',name=f'{plan.stem}/{seed}_{inner}_{k}',k=k,seed=seed,phase='hold',
                         parent=f'a00/{inner}{seed}',method='growth',inner=inner,history=[],probe=40,
                         rule='loo',count=8,placement='late2',batch=64,steps=[0,30,60,90,120],
                         lr=.0003,strength=.02,freeze_bn=True,graph=True)
                with torch.cuda.stream(torch.cuda.Stream()):
                    tr.adapt(job)
                p=Path(job['name'])
                r=json.loads(p.with_suffix('.json').read_bytes())
                summary={key:r[key] for key in ('name','times','seconds','peak','bytes','pt_sha','npz_sha')}
                summary['npz_bytes']=p.with_suffix('.npz').stat().st_size
                reports.append(summary)
                save(plan.with_suffix('.json'),reports)
