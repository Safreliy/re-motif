"""Recompute the XXI smoke delta from all XXII case receipts without worker comparisons."""
import json,sys,zipfile
from pathlib import Path
from check_s import sha,require

def checked(path,h):
    b=path.read_bytes()
    require(sha(b)==h,path)
    return json.loads(b)

def replay(plans,results,seal):
    archive=Path('context/files/mosaic21-6123731f.zip')
    require(sha(archive.read_bytes())=='69061b45033f38bbef1b77664604a02dd4ef93dfb0197a063101f9509345a54e','archive')
    z=zipfile.ZipFile(archive)
    pins=checked(plans/'S-open-build.json',seal)
    for arm in ['dp6','shared2001']:
        ref=[r['actual'] for r in map(json.loads,z.read(f'mosaic21/results/run01-cuda-smoke/{arm}.jsonl').splitlines()) if r['event']=='smoke_row']
        name='manifest-'+arm+'.json'
        h=pins[name]['sha256']
        plan=checked(plans/name,h)
        bound=checked(plans/f'binding-{arm}.json',plan['profile_sha256'])
        require(bound['arm']==arm and plan['require_match'] is True and plan['stage']=='smoke',arm)
        d=results/arm
        term=json.loads((d/'terminal.json').read_bytes())
        require(term['plan_sha256']==h and term['status']=='complete' and not term['missing'],arm)
        require(len(ref)==30==len(list(d.glob('case-*.json'))),arm)
        nll=[]
        logit=[]
        for i,(expected,task,digest) in enumerate(zip(ref,plan['tasks'],term['receipts'],strict=True)):
            record=checked(d/f'case-{i:05d}.json',digest)
            r=record['row']
            require(record['plan_sha256']==h and r['case_id']==task['case_id'] and r['stop']=='fixed',i)
            require(r['token_sha256']==r['input_sha256']==task['input_sha256']==expected['token_sha256'],i)
            x=r['observed']
            for k,v in expected.items():
                if k=='nll_sum':
                    delta=abs(x[k]-v)
                    require(delta<=2**-14 and x['targets']==255,i)
                    nll.append(delta)
                elif k=='logits':
                    require(len(v)==4 and x[k]==v,i)
                    logit.extend(abs(a-b) for a,b in zip(x[k],v))
                else:
                    require(x[k]==v,(i,k))
        require(len(nll)==18 and len(logit)==48,arm)
        print(arm,'30/30','NLL max abs delta',max(nll),'48 logits max abs delta',max(logit),'terminal',sha((d/'terminal.json').read_bytes()))

if __name__=='__main__':
    replay(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
