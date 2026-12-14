"""Read MB51/MT51 with integer bit extraction and check frozen matrix payloads."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from audit_splits import require
from stats import decision


def bits(raw, pos, width):
    begin,stop=pos//8,(pos+width+7)//8
    require(stop<=len(raw),'truncated')
    return (int.from_bytes(raw[begin:stop],'big') >> (stop*8-pos-width)) % (1<<width)


def unpack(raw):
    require(raw[:4]==b'MB51' and not raw[6]&0xE0, 'matrix bank format')
    pos=64
    def read(n):
        nonlocal pos
        v=bits(raw,pos,n)
        pos+=n
        return v
    defs=[]
    size=16
    for _ in range(raw[7]):
        outputs=[]
        for _ in range(read(1)+1):
            edges=[]
            for _ in range(2):
                source=read(5)
                binding=[read(4) for _ in range(9)]
                sign=read(3)
                gain=(1.,.25,.5,.75)[sign//2]*(-1 if sign%2 else 1)
                require(source<size and max(binding)<9, 'port')
                edges.append([source,binding,gain])
            outputs.append(edges)
        defs.append(outputs)
        size+=len(outputs)
    offset=(pos+7)//8
    require(bits(raw,pos,offset*8-pos)==0,'bank padding')
    return defs,offset,size


@lru_cache(maxsize=32)
def source(path):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==json.loads(path.with_suffix('.json').read_bytes())['pt_sha'],'source SHA')
    return torch.load(path,map_location='cpu',weights_only=True)


def matrix_payload(root,archive):
    output=[]
    with zipfile.ZipFile(archive) as z:
        for entry in json.loads(z.read('index.json')):
            row=entry['meta']
            check=source(root/row['source'])
            spec=check['hard']
            bank=z.read(entry['bank']+'.bank')
            task=z.read(entry['task']+'.task')
            require(sha256(bank).hexdigest()==entry['bank'] and sha256(task).hexdigest()==entry['task'],'file SHA')
            require(task[:4]==b'MT51' and task[5:21]==sha256(bank).digest()[:16], 'bank reference')
            width=int.from_bytes(bank[4:6],'little')
            classes=10 if row['task']=='c10all' else 5
            require(width==spec['width'] and classes==task[4],'dimensions')
            flags=sum((1<<i)*int(spec.get(f,False)) for i,f in enumerate(('spatial','growth','skip','unit','pyramid')))
            require(flags==bank[6], 'spec flags')
            defs,start,choices=unpack(bank)
            require(defs==spec['defs'],'changed definitions')
            reference=b''.join(v.numpy().astype('<f4',copy=False).tobytes() for k,v in check['state'].items()
                               if k.startswith('bank.') and v.is_floating_point())
            require(reference==bank[start:], 'changed shared weights or running statistics')
            depth=(choices-1).bit_length()
            count=6*width*4
            ids=[bits(task,168+depth*i,depth) for i in range(count)]
            require(max(ids)<choices,'inactive address')
            end=21+(count*depth+7)//8
            require(bits(task,168+count*depth,8*(end-21)-count*depth)==0,'task padding')
            hard=dict(spec,tasks=1,ids=np.reshape(ids,(6,width,4)).tolist())
            require(sha256(json.dumps(hard,sort_keys=True).encode()).hexdigest()==row['map_sha'],'deployed map')
            head=np.frombuffer(task[end:],dtype='<f4')
            require(head.size==(4*width+1)*classes and np.isfinite(head).all(),'head')
            sizes=dict(bank_header=64,defs=8*(start-8),weights=8*len(reference),task_header=168,
                       head=32*len(head),routes=8*(end-21),bank=8*len(bank),task=8*len(task))
            cost={str(n):sizes['bank']/n+sizes['task'] for n in (1,16,100)}
            require(all(entry['budget'][k]==v for k,v in sizes.items()) and entry['budget']['total']==cost,'budget')
            output.append((row,entry['bank'],sizes,cost))
    return output


def audit(root,files):
    torch.set_num_threads(1)
    summaries=defaultdict(dict)
    by_source={}
    seen=set()
    for archive in files:
        for row,key,lengths,cost in matrix_payload(root,archive):
            ds='c10' if row['task']=='c10all' else 'c100'
            cell=row['task'],row['bank'],row['support']
            group=(row['split'],ds,row['k'],row['method'])
            require((group,cell) not in seen, 'duplicate')
            seen.add((group,cell))
            require(by_source.setdefault(row['source'],key)==key,'bank drift')
            summaries[group][cell]=dict(**lengths,**cost)
    out={}; decision_bits={}
    for (split,ds,k,m),values in sorted(summaries.items()):
        label=f'{split}_{ds}_K{k}'
        mean={name:float(np.mean([v[name] for v in values.values()])) for name in next(iter(values.values()))}
        out.setdefault(label,{})[m]=dict(n=len(values),mean=mean)
        if split=='test' and k==100 and m in ('static','frequency'):
            method='spatial_growth' if m=='frequency' else 'spatial_static'
            decision_bits.setdefault(ds,{})[method]={cell:x['16'] for cell,x in values.items()}
    return dict(cells=len(seen),sources=by_source,summary=out),decision_bits


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('archives',type=Path,nargs='+')
    p.add_argument('--main',type=Path)
    args=p.parse_args()
    report,prices=audit(args.root,args.archives)
    if args.main:
        stats=json.loads(args.main.read_bytes())
        report['decision']={d:decision(stats[d]['effects']['growth_spatial'],d,prices[d])
                            for d in ('c100','c10')}
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))
