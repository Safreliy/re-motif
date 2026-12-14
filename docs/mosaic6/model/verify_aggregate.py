"""Offline checks of the compact aggregate. No model, images or raw logits required."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHA = '3582d0d40040e546b4e209e2f29bd0f77680a1b4943e8e17f70c5bc13bad64ee'


def check(test,label):
    if not test:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_delta(row,mode):
    diff = row[mode+'_pp']*row['n']*5
    check(abs(diff-round(diff))<1e-7,'fractional number of correct predictions')
    check(abs(diff)<=row['changes_'+mode]+1e-7<=row['n']*500+1e-7,'flips inconsistent with change')
    return round(diff)


def verify():
    artifact = ROOT/'audit_probes.json'
    check(digest(artifact)==SHA,'unexpected operator summary')
    data = json.loads(artifact.read_bytes())
    frozen = json.loads((ROOT/'freeze.json').read_bytes())
    check(data['verifier']==frozen['files']['check_probe.py']==digest(
        ROOT.parents[2]/'experiments/mosaic6/model/check_probe.py'),'verifier')
    check(data['wrapper']==digest(ROOT/'audit_local.py'),'launcher')
    expected = {f'{prefix}{i:02}{suffix}' for i in range(20)
                for prefix,suffix in [('m20s','scores.jsonl.gz'),('m20s','classes.jsonl.gz'),
                                      ('t20s','.json.gz')]}
    files = data['files']
    check(len(files)==60 and {f['path'] for f in files}==expected,'incomplete file list')
    check(all(f['bytes']>0 and len(bytes.fromhex(f['sha256']))==32 for f in files),'hash format')
    groups = data['summary']
    check(len(groups)==2 and {g['inner'] for g in groups}=={'identity','silu'},'scope')
    active,nonempty,deltas = 0,0,[0,0]
    for g in groups:
        check(g['orders']==[0,1,2] and g['seeds']==list(range(20)),'design')
        total = g['total']
        check(total['n']==420 and sum(g['lineage_lengths'].values())==total['active'],'coverage')
        active += total['active']
        nonempty += total['nonempty']
        for i,mode in enumerate(('fixed','refit')):
            deltas[i] += count_delta(total,mode)
        for key,n in [('positions',7),('by_order',3)]:
            part = g[key]
            check(len(part)==n and all(r['n']==420//n for r in part),'incomplete partition')
            check(all(r['sites']==r['n']*96 and 0<=r['nonempty']<=r['n']
                      and r['nonempty']<=r['active']<=r['sites'] for r in part),'invalid call counts')
            for field in ('n','sites','active','nonempty','changes_fixed','changes_refit'):
                check(sum(r[field] for r in part)==total[field],key+' mismatch '+field)
            for mode in ('fixed','refit'):
                check(sum(count_delta(r,mode) for r in part)==count_delta(total,mode),key+' effects')
    check(frozen['expected']==840 and data['mismatches']==0,'failed operator run')
    check(data['checked']==dict(links=active,parent_checks=3360,probe_predictions=420000,
          probe_rows=840,recomputed_accuracies=2520,recomputed_changes=1680),'coverage mismatch')
    print('rows=840 nonempty=%d inherited_sites=%d fixed_pp=%.6f refit_pp=%.6f'%
          (nonempty,active,deltas[0]/4200,deltas[1]/4200))


if __name__=='__main__':
    verify()
