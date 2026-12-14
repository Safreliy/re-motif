"""Synthetic UI smoke fixtures. Never imported by the evidence-based renderer."""
from .evidence import architectures


def charts():
    values={}
    methods={}
    for i,m in enumerate(('LR','LC','NR','NC')):
        costs=[]
        for j in range(8):
            fit=.20+i*.05+j*.003
            retained=180000+(j*180000 if m.endswith('R') else j*5000)
            costs.append(dict(fit_s=fit,probe_s=.02+i*.001,cumulative_s=fit*(j+1),
                              amortized_s=fit+30/(j+1),retained_bytes=retained,
                              resume_bytes=retained+180000*int(m.endswith('R'))))
        methods[m]=dict(position=costs,storage=retained,fit_sd=.03,fit_s=.3,source=dict(fit_s=30.))
    for domain in ('c100','c10all'):
        n=10 if domain=='c10all' else 5
        tasks=['c10all'] if n==10 else [f'c{i}' for i in range(12,20)]
        conf={}
        switches={}
        for m in methods:
            arr=[[50 if i==j else (5+(i+j)%4) for i in range(n)] for j in range(n)]
            conf[m]={task:dict(probe=arr,adapt=arr) for task in tasks}
        for f in ('L','N'):
            rec=dict(lost=4,gained=8,changed_wrong=4,n=100)
            switches[f]={task:dict(probe=rec,adapt=rec) for task in tasks+['all']}
        values[domain]=dict(costs=methods,confusion=conf,switches=switches)
    return dict(datasets={'20':values,'100':values},architectures=architectures(dict(models={},timings={})))
