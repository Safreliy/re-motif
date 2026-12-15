"""Time the shipped CLI's actual warm query path on dev, including exact CPU lookup."""
import json
import math
from argparse import Namespace
from pathlib import Path
from time import perf_counter

import torch
from mosaic8.search.__main__ import Search
from mosaic8.search.evaluate import read
from mosaic8.search.index import sha


def measure(call):
    torch.cuda.synchronize()
    start=perf_counter()
    answer=call()
    torch.cuda.synchronize()
    return (perf_counter()-start)*1000,answer


def main():
    out=Path('cli_timing')
    out.mkdir(exist_ok=False)
    plan=Path('mosaic8/train/plans/ce_selection.json')
    selected=json.loads(plan.read_text(encoding='utf8'))['variants']
    roles=['base','primary','matched_control','lora_control']
    args=Namespace(domain='pg',use_map='base',top=3,query_limit=96,rebuilt=False,
                   model='../bge-m3',device='cuda',data=Path('data'),cache=Path('cache'),
                   profile=None,map_pg=None,map_fiqa=None)
    started=perf_counter()
    session=Search(args)
    torch.cuda.synchronize()
    report=dict(model_and_pg_s=perf_counter()-started,selection_sha256=sha(plan),seed=81,
                torch_threads=torch.get_num_threads(),top=args.top,warmup=12,runs=[])
    for domain in ('pg','fiqa'):
        questions=read(args.data/domain/'dev.jsonl')
        report[domain+'_base_select_ms'],_=measure(lambda: session.select(domain,'base'))
        seen={}
        for i,role in enumerate(roles+roles[::-1]):
            if role!='base':
                variant,=[v for v in selected if v['role']==role and v['map_domain']==domain]
                name,=[k for k in variant['inputs'] if k.endswith('.81.pt')]
                if sha(Path(name))!=variant['sha256'][name]:
                    raise ValueError('changed map '+name)
                session.maps[domain]=Path(name)
            switch,_=measure(lambda:session.select(domain,'base' if role=='base' else domain))
            for question in questions[:report['warmup']]:
                session.query(question['text'])
            times=[]
            target=out/f'{domain}.{i}.{role}.jsonl'
            with target.open('w',encoding='utf8') as f:
                for question in questions:
                    elapsed,result=measure(lambda:session.query(question['text']))
                    times.append(elapsed)
                    f.write(json.dumps(dict(id=question['id'],hits=[
                        [h['id'],h['score']] for h in result['hits']]))+'\n')
            digest=sha(target)
            if seen.setdefault(role,digest)!=digest:
                raise ValueError('return changed '+role)
            record=dict(domain=domain,role=role,step=i,select_ms=switch,
                        index_sha256=session.index_hash,map_sha256=session.map_hash,
                        rankings=target.name,sha256=digest,query_ms=times)
            for p in (50,95):
                record[f'p{p}_ms']=sorted(times)[math.ceil(len(times)*p/100)-1]
            report['runs'].append(record)
            print(domain,i,role,len(times),record['p50_ms'],record['p95_ms'])
    (out/'timings.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
