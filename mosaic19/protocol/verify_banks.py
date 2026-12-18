"""Verify the frozen K176 deployment manifest and compare local errors on the same 4 docs."""
import json
import math
from pathlib import Path
from statistics import geometric_mean
import sys
from .verify_selection import SOURCE, require
from .check_controls import interval


def verify(root):
    plan = json.loads((root/'banks_all_K176_q4x131_0_40.json').read_bytes())
    captures = {(r['layer'],r['split']):r for r in json.loads((root/'teacher_all.json').read_bytes())}
    require(set(plan)==set(map(str,range(40))) and len({p['sha256'] for p in plan.values()})==40,'manifest')
    n = 3*512*2048
    payload = n*(131*4+45*3)//8 + n*176//64 + 176*512*4 + 256*2*12
    keys = ('initial','trained','trained_no_sharing')
    docs = ('0','1','2','3')
    records = []
    for i in range(40):
        name = f'L{i:02}_K176_S2_R0_all_q4x131'
        p = plan[str(i)]
        d = json.loads((root/f'bank_{name}.json').read_bytes())
        a = d['args']
        require((a['layer'],a['k'],a['s'],a['rank'],a['q4'],a['seed'],a['steps'])==(i,176,2,0,131,1901,128),name)
        require(d['path']==p['path']==f'runs/bank/{name}.pt' and d['sha256']==p['sha256'],name)
        require(p['payload']==sum(d['payload'].values())==payload<=d['bytes']==p['bytes'],name)
        require(p['dev']==d['trained']['moe_nmse'] and d['identity']['expert_nmse']<=.001,name)
        require(d['trainable']==176*512+512 and d['delta_gain_l2']>0 and d['history'][-1][0]==127,name)
        require(d['freq']==captures[i,'train']['counts'],name)
        require(set(d['inputs'])=={'train','calibration','dev'},name)
        for j,split in enumerate(('train','calibration','dev'),1):
            value = d['inputs'][split]
            source = captures[i,split]
            require(value['sha256']==source['sha256'] and value['tokens']==source['tokens'],name)
            require(value['docs']==[str(j*100000+t) for t in range(source['docs'])],name)
        for key in keys:
            actual = local(d,key,docs)
            require(math.isclose(actual,d[key]['moe_nmse'],rel_tol=2e-5),name)
        records.append(d)
    def aggregate(key,draw):
        return geometric_mean(local(d,key,draw) for d in records)
    def contrast(key):
        def delta(draw):
            return aggregate('trained',draw)-aggregate(key,draw)
        return dict(delta=delta(docs),ci95=interval(docs,delta),
                    improved_layers=[i for i,d in enumerate(records) if local(d,'trained',docs)<local(d,key,docs)])
    files = sum(d['bytes'] for d in records)
    return dict(payload_bytes=payload*40,files_bytes=files,ratio_files=40*SOURCE/files,
                trainable=sum(r['trainable'] for r in records),
                local_geometric_mean={key:aggregate(key,docs) for key in keys},
                vs_initial=contrast('initial'),vs_masked=contrast('trained_no_sharing'))


def local(d,key,draw):
    rows = d[key]['docs']
    return sum(rows[j][2] for j in draw)/sum(rows[j][3] for j in draw)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
