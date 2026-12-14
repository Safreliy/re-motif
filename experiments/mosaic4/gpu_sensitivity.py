"""Supplementary 7fd09ad sensitivity series; never pool with the primary sample."""
import itertools
import json
from pathlib import Path
import sys
from gpu_plan import source, DIGEST
from gpu_confirm import episode, PAIRS, TASKS


def write(folder):
    folder.mkdir(exist_ok=True)
    for key,mode in [('v01','spatial'),('v02','dag')]:
        source(folder/(key+'.ready'),range(5,20),mode=mode)
    for group,k in [(1,100),(2,20)]:
        for index in range(3):
            jobs=[]
            start=5*(index+1)
            for s,r,t,m in itertools.product(range(start,start+5),range(3),TASKS,PAIRS):
                job=episode(m,t,s,r,k)
                lib='v01' if job['mode']=='spatial' else 'v02'
                number=2*(s-5)+int(m.endswith('_grow'))
                job['source']=f'{lib}/{number:05}.pt'
                jobs.append(job)
            payload=dict(manifest=DIGEST,freeze_commit='805de88',extension='7fd09ad',
                         test_sha256='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086',
                         jobs=jobs)
            (folder/f'v{group}0{index}.ready').write_text(json.dumps(payload,separators=(',',':')))


if __name__=='__main__':
    write(Path(sys.argv[1]))
