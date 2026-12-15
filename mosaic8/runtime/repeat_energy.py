"""Submit or verify predeclared measurements, separately from the evaluation plan."""
import argparse
import json
import time
from pathlib import Path

from .archive import digest
from .enqueue import submit
from .energy_comparison import compare


PLAN = Path('mosaic8/runtime/plans/repeat_energy.json')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def initial(job):
    rows=[]
    for tag in ('fp16','bias'):
        for suffix in ('','.r1') if job['first_steady'] else ('',):
            path=Path(job['first'])/(tag+suffix+'.json')
            stats=load(path)['large']
            rows.append(dict(path=path.as_posix(),sha256=digest(path),
                             qps=stats['queries_per_s'],seconds=stats['throughput_s'],
                             tokens_sha256=stats['tokens_sha256'],
                             nvml_J_1k=stats['board_J_1k'] if job['first_steady'] else None))
    if len({r['tokens_sha256'] for r in rows})!=1:
        raise ValueError('unpaired original tokens')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('check','submit','report'))
    p.add_argument('--sha',required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--deadline',type=float)
    args=p.parse_args()
    if digest(PLAN)!=args.sha:
        raise ValueError('changed measurement plan')
    report=[]
    for job in load(PLAN)['jobs']:
        name=job['id']
        if any(digest(Path(k))!=v for k,v in job['sha256'].items()):
            raise ValueError('changed measurement inputs '+name)
        original=initial(job)
        if args.mode=='submit':
            path=Path('jobs')/(name+'.job')
            if path.exists():
                if load(path)!=job['argv']:
                    raise ValueError('unexpected job '+name)
                continue
            if args.deadline is None or time.time()+270*(1+len(report))>args.deadline:
                print('budget limit before',name)
                break
            print(submit(name,job['argv']))
        row=dict(job=name,first=original)
        if args.mode=='report':
            if not (Path('jobs')/(name+'.done')).exists():
                print('not complete:',name)
                continue
            directory=Path(job['argv'][job['argv'].index('--out')+1])
            result=compare(directory,Path('power.csv'))
            if result['batch']!=32 or original[0]['tokens_sha256']!=result['windows'][0]['tokens_sha256']:
                raise ValueError('repeat changed the B32 token sequence '+name)
            row['repeat']=result
            print(name,result['ratios'])
        report.append(row)
    if args.out:
        with args.out.open('x',encoding='utf8') as f:
            json.dump(report,f,indent=2)
    print(len(report),args.mode)


if __name__=='__main__':
    main()
