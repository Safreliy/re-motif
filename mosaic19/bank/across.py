"""Describe layer-local NMSE on one common pilot, jointly resample documents."""
from itertools import product
from statistics import geometric_mean
from pathlib import Path
import json
import sys


def aggregate(logs, methods):
    assert all(log['inputs']['dev']['docs']==['300000','300001','300002','300003'] for log in logs)
    def score(method,ids):
        values=[]
        for log in logs:
            docs=log[method]['docs']
            values.append(sum(docs[i][2] for i in ids)/sum(docs[i][3] for i in ids))
        return geometric_mean(values)
    def pack(method):
        delta=[]
        strata={}
        for key in ('rare','unseen','frequent'):
            count,err,energy=[sum(z) for z in zip(*(l[method]['strata'][key] for l in logs))]
            strata[key]=dict(count=count,nmse=err/energy if energy else None)
        for ids in product('0123',repeat=4):
            delta.append(score('trained',ids)-score(method,ids))
        delta.sort()
        wins=sum(l['trained']['moe_nmse']<l[method]['moe_nmse'] for l in logs)
        return dict(geomean=score(method,'0123'),delta=score('trained','0123')-score(method,'0123'),
                    ci=[delta[6],delta[249]],wins=wins,expert_pooled=strata)
    return {method:pack(method) for method in methods}


if __name__=='__main__':
    root=Path(sys.argv[1])
    suffix=sys.argv[2] if len(sys.argv)>2 else 'K176_S2_R0_all_q4x131'
    logs=[json.loads((root/f'bank_L{i:02}_{suffix}.json').read_text(encoding='utf8')) for i in range(40)]
    methods=['quant_pruned','initial','trained_no_sharing','trained']
    if suffix=='B7':
        methods.append('trained_diagonal')
    print(json.dumps(aggregate(logs,methods),indent=2))
