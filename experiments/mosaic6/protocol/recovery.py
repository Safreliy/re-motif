"""Bind restart records to the locked plan and to published aggregate inputs."""
import argparse
import json
from pathlib import Path

from .coverage import expected
from .panel import read_rows
from .raw import check, file_sha, sha


def archived_matches(info, jobs, path):
    old = info['archived']
    scores = list(read_rows([path]))
    fresh = {r['name']:r for r in scores}
    check(len(fresh)==len(scores)==len(jobs) and fresh.keys()==jobs.keys(), 'repeat job set')
    for name,job in jobs.items():
        row=fresh[name]
        parent=job['parent']
        check(row['parent']==parent, 'wrong parent')
        if parent in fresh:
            check(fresh[parent]['pt_sha']==row['parent_sha'],'broken chain')
    counts={}
    for ext in ('pt','npz'):
        counts[ext]=0
        for i in range(68):
            suffix=f'{i:05}'
            size,digest=old[suffix+'.'+ext]
            current=fresh[info['group']+'/'+suffix][ext+'_sha']
            if suffix=='00067':
                check(0<=size<2**28 and sha(bytes(size))==digest!=current,'not zeroed')
            else:
                check(digest==current,'different '+suffix+'.'+ext)
                counts[ext]+=1
    return counts


def verify(lockfile, schedule, recovery, audits=(), root=None):
    plans=expected(lockfile,schedule)
    group='m100s16'
    jobs=plans[group]
    info=json.loads(recovery.read_bytes())
    digest=json.loads(lockfile.read_bytes())['plans'][group+'.plan']
    check(info['group']==group and digest==info['plan_sha'],'plan identity')
    attempts=[info[k] for k in ('prior','retry','complete')]
    for row in attempts:
        check(row['sha256']==digest and row['plan']==group+'.plan','changed parameters')
    first,second,third=attempts
    check('end' not in first and second['code']!=0 and third['code']==0,'attempt codes')
    check(first['start']<second['start']<second['end']<third['start']<third['end'],'attempt times')
    check(len(jobs)==72 and info['counts']['parents']==72,'plan size')
    for suffix in ('pt','npz','json'):
        c=info['counts']
        same='matching_json_digests' if suffix=='json' else 'identical_'+suffix
        check(c['prior_'+suffix]==68 and c['fresh_'+suffix]==72 and c[same]==67,'file counts')
    missing=info['exceptions']
    check(len(missing)==3 and all(r[2] for r in missing) and
          {r[0] for r in missing}=={'00067.'+s for s in ('json','pt','npz')}, 'zeroed files')
    bad=jobs[group+'/00067']
    check((bad['seed'],bad['task'],bad['pos'],bad['order'],bad['inner'])==
          (16,'c14',5,2,'silu'),'unexpected interruption')
    published=info['published']
    inputs={group+n+'.jsonl.gz' for n in ('classes','scores')}
    check(set(published)==inputs|{group+'.rows.jsonl.gz',group+'.artifacts.json.gz'},'manifest')
    for audit in audits:
        h=json.loads(audit.read_bytes())['inputs_sha256']
        check(all(h[n]==published[n] for n in inputs),'different published inputs')
    matches={}
    if root:
        for name, value in published.items():
            check(file_sha(root/name)==value,'file SHA '+name)
        matches=archived_matches(info,jobs,root/(group+'scores.jsonl.gz'))
    return dict(archived_matches=matches,group=group, digest=digest, jobs=len(jobs), checked_audits=len(audits),
                checked_files=len(published) if root else 0,
                repeat_seconds=third['end']-third['start'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/mosaic6/results'))
    p.add_argument('--docs',type=Path,default=Path('docs/mosaic6/protocol'))
    p.add_argument('--files-only',action='store_true',help='before aggregate audits are available')
    args=p.parse_args()
    folder=args.root
    print(verify(folder/'lock.json',folder/'schedule.zip',folder/'interruption/check.json',
                 [] if args.files_only else [args.docs/'audit-extensions.json',args.docs/'audit-all.json'],folder))
