"""Summarize L20 train size, comparing 128 steps and calibration-selected steps."""
import sys
import csv
import json
from pathlib import Path
from .analyze import paired


def rows(log):
    base=log['initial']
    for n,run in log['runs'].items():
        scores=run['calibration']
        best=int(min(scores,key=scores.get))
        assert best==run['selected_step']
        for role,t in [('initial',0),('selected',best),('last',128)]:
            x=base if t==0 else run[role]
            lo,hi=paired(base['docs'],x['docs'])
            row=dict(train=n,role=role,step=t,cal=scores[str(t)],dev=x['moe_nmse'],
                     delta=x['moe_nmse']-base['moe_nmse'],lo=lo,hi=hi,expert=x['expert_nmse'])
            for key in ('rare','unseen','frequent'):
                count,err,norm=x['strata'][key]
                row[key+'_slots']=count
                row[key]=err/norm if norm else None
            yield row


def documents(log):
    for doc,values in log['initial']['docs'].items():
        row=dict(doc=doc,initial=values[2]/values[3])
        for n,run in log['runs'].items():
            for role in ['selected','last']:
                data=run[role]['docs'][doc]
                row[role+n]=data[2]/data[3]
        yield row


def curve(log):
    for n,run in log['runs'].items():
        for t,value in run['calibration'].items():
            yield dict(train=n,step=t,moe_nmse=value,selected=int(t)==run['selected_step'])


if __name__=='__main__':
    fn={'docs':documents,'curve':curve}[sys.argv[2]] if len(sys.argv)>2 else rows
    table=list(fn(json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))))
    out=csv.DictWriter(sys.stdout,fieldnames=list(table[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(table)
