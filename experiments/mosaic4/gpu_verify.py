"""Validate collected records, resume completeness and checkpoint digests."""
import json
import hashlib
import sys
from pathlib import Path


def verify(root,name,*,direct=False):
    plan=(root/(name+'.plan')).read_bytes()
    if not direct:
        window=json.loads((root/(name+'.done')).read_bytes())
        assert hashlib.sha256(plan).hexdigest()==window['sha256'] and window['code']==0
    request=json.loads(plan)
    jobs=request['jobs']
    if request.get('extension')=='9b13fe6':
        config=request['prefix']
        assert config['root']==name
        if config['stage']=='source':
            jobs=[dict(method='iii_exact_source',seed=s,steps=1000,batch=64) for s in range(5)]
        else:
            tasks=[f'c{i:02}' for i in range(12,20)]+['c10all']
            jobs=[dict(method='iii_exact',seed=s,support=r,task=t,k=config['k'],
                       source=f'i01/{s:05}.pt',steps=200,batch=128,split='test')
                  for s in range(5) for r in range(3) for t in tasks]
    assert len(jobs)==len(list((root/name).glob('[0-9]*.json')))
    for i,job in enumerate(jobs):
        result=json.loads((root/name/f'{i:05d}.json').read_bytes())
        assert all(result[key]==value for key,value in job.items())
        assert result['checkpoint']==f'{name}/{i:05d}.pt'
        assert hashlib.sha256((root/result['checkpoint']).read_bytes()).hexdigest()==result['sha256']
        assert result['seconds']>0
        if result['method']=='iii_exact':
            assert hashlib.sha256((root/result['source']).read_bytes()).hexdigest()==result['source_sha']
        if result.get('split')=='test':
            assert result['n']==len(result['pred'])==(10000 if result['task']=='c10all' else 500)
    return len(jobs)


if __name__=='__main__':
    for name in sys.argv[2:]:
        if name!='--direct':
            print(name,verify(Path(sys.argv[1]),name,direct='--direct' in sys.argv))
