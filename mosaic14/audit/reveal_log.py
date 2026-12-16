"""Check the operator's queue and stdout against a published freeze digest."""
import argparse
import json
import re
from pathlib import Path

if __package__:
    from .campaign import pinned, sha
    from .paired import require
else:
    from campaign import pinned, sha
    from paired import require


def check_log(raw, digest, *, before=False):
    plan = pinned(raw/'freeze.json',digest)
    events = [r for r in map(json.loads,(raw/'events.jsonl').read_bytes().splitlines())
              if r[1] in ('start','end') and r[2] in ('freeze','reveal')]
    jobs = ['freeze'] if before else ['freeze','reveal']
    require([(r[1],r[2]) for r in events]==[(e,j) for j in jobs for e in ('start','end')],
            'unexpected freeze or reveal events')
    times = [r[0] for r in events]
    require(times==sorted(times),'queue time order')
    for start,end in zip(events[::2],events[1::2]):
        job = start[2]
        require(end[3]==0 and (raw/(job+'.rc')).read_text().strip()=='0','exit status '+job)
        args = start[4]
        require(args[0]=='src/'+job+'.py','script '+job)
        expected = {'--root':'raw','--sealed':'sealed2'}
        if job=='freeze':
            expected.update({'--list':'ids.json','--out':'raw/freeze.json'})
        else:
            expected.update({'--freeze':'raw/freeze.json','--sha':digest})
        require(len(args)==1+2*len(expected) and dict(zip(args[1::2],args[2::2]))==expected,
                'queue command '+job)
    require(digest in (raw/'freeze.log').read_bytes().decode(errors='replace').splitlines(),
            'freeze stdout hash')
    if before:
        return {'freeze':digest,'reveal_started':False}
    lines = (raw/'reveal.log').read_bytes().decode(errors='replace').splitlines()
    printed = [line.split() for line in lines if re.fullmatch(r'\S+\s+[0-9a-f]{64}',line)]
    names = [r['name'] for r in plan['runs']]
    require([r[0] for r in printed]==names,'reveal stdout sequence')
    last = times[2]
    for name,reported in printed:
        blob = (raw/name/'sealed.jsonl').read_bytes()
        require(sha(blob)==reported,'score file hash '+name)
        row = json.loads(blob)
        require(row['name']==name and row['freeze_sha256']==digest,'score identity '+name)
        require(last<=row['utc_epoch']<=times[3] and row['eval_s']>0,'score time '+name)
        last = row['utc_epoch']
    return {'freeze':digest,'reveal_jobs':1,'checked_scores':len(names),
            'queue_seconds':times[3]-times[2]}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('digest')
    p.add_argument('--before',action='store_true',help='only check queue through freeze')
    a = p.parse_args()
    print(json.dumps(check_log(a.raw,a.digest,before=a.before)))
