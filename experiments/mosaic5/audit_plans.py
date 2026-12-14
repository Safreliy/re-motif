"""Reconcile the lock, 60 immutable schedules and newly bound plan files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from audit_release import verify_freeze
from audit_splits import DOC, MANIFEST_SHA, require
from audit_stages import audit as stages, digest


def verify(root):
    opening=json.loads((DOC/'audit_open.json').read_bytes())
    verify_freeze(opening['freeze'])
    text=(DOC/'freeze.md').read_text()
    require(opening['sha256']==sha256((DOC/'test.json').read_bytes()).hexdigest(),'index')
    for name in ('stages.json','b50.lock.json','q01.plan','b50.plan'):
        require(sha256((root/name).read_bytes()).hexdigest() in text,'unsealed file '+name)
    cert=(root/'test-server.sha256.txt').read_text().splitlines()
    require(cert[1].strip().lower()==opening['sha256'] and 'completed successfully' in cert[-1],'RTX CertUtil')
    counts=stages(root)
    require(counts==json.loads((DOC/'audit_stages.json').read_bytes()),'stage drift')
    descriptions=json.loads((root/'stages.json').read_bytes())
    sealed=json.loads((root/'b50.lock.json').read_bytes())
    expected={f.stem for f in root.glob('t*.plan') if re.fullmatch(r't\d{3}[a-z]\d',f.stem)}
    require(expected==set(descriptions),'plan inventory')
    seen=set()
    output={}
    for name,summary in descriptions.items():
        raw=(root/(name+'.plan')).read_bytes()
        spec=json.loads(raw)
        jobs=spec['jobs']
        require(digest(jobs)==summary['sha256'] and len(jobs)==summary['rows'],name)
        source={j['source'] for j in jobs if 'source' in j}
        require(spec['expected_sha']=={p:h for p,h in sealed.items() if p.endswith('.py') or p in source},name)
        require(spec['freeze_commit']==opening['freeze'] and spec['test_sha256']==opening['sha256'],name)
        require(spec['deterministic'] and spec['splits']==MANIFEST_SHA,name)
        for job in jobs:
            require(job['id'] not in seen,'duplicate job ID')
            seen.add(job['id'])
        output[name]=dict(jobs=len(jobs),sha256=sha256(raw).hexdigest())
    require(len(seen)==4290,'unique jobs')
    return dict(index=opening['sha256'],freeze=opening['freeze'],jobs=len(seen),plans=output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.root),indent=2))
