"""Read-only audit of operator evidence in a checked-out tree. Only the stdlib is needed."""
from hashlib import sha256
import json

import gpu_audit
import gpu_extra_audit
import gpu_fold_audit
import gpu_budget_audit
import gpu_shift_audit
from gpu_ledger import get,records,ledger,ROOT
from gpu_reproduce import canonical


def check_replay():
    summary=get(ROOT/'ze0/prefix.json')
    assert not summary['content_diffs'] and summary['records']==summary['pt_identical']==1100
    original=[row for name in ('f01','h01','t100','t200') for row in records(ROOT/name)]
    rerun=map(json.loads,(ROOT/'ze0/rerun.jsonl').read_text().splitlines())
    totals={'models':0,'scores':0,'predictions':0}
    for old,new,pair in zip(original,rerun,records(ROOT/'ze0'),strict=True):
        assert pair['id']==old['checkpoint']==new['checkpoint']
        assert pair['sha256']==[old['sha256'],new['sha256']] and old['sha256']==new['sha256']
        assert all(a==b for a,b in pair['fields'].values()) and not pair['differences']
        if old['method']=='source':
            fields={'log':old['log']}
            assert new['log']==old['log']
        else:
            for k in ('method','seed','task','k','support','adapt','source','pred','correct','n'):
                assert old[k]==new[k]
            fields=dict(scores=old['log']['correct'],winner=old['log']['winner'],pred=old['pred'])
            assert new['log']['correct']==fields['scores'] and new['log']['winner']==fields['winner']
            totals['scores']+=len(fields['scores'])
            totals['predictions']+=len(fields['pred'])
        for k,value in fields.items():
            assert pair['fields'][k]==[canonical(value)]*2
        totals['models']+=1
    assert totals==dict(models=1100,scores=34560,predictions=1680000)
    assert not get(ROOT/'rtx/prefix.json')['different']
    rtx2=get(ROOT/'rtx2/prefix.json')['records']
    assert len(rtx2)==4 and all(r['same'] for r in rtx2)
    deep=get(ROOT/'zd0/prefix.json')
    hashes=[(r['checkpoint'],sha256(bytes(r['pred'])).hexdigest())
            for r in records(ROOT/'z90') if 'pred' in r]
    assert len(hashes)==deep['maps']==1200 and deep['disagreements']==0
    assert sha256(json.dumps(hashes,separators=(',',':')).encode()).hexdigest()==deep['prediction_sha']
    return totals


def check():
    saved=get(ROOT/'ledger.json')
    assert saved['final']
    assert {f.stem for f in ROOT.glob('*.plan')}=={f.stem for f in ROOT.glob('*.done')}
    assert saved==ledger(final=True)
    artifacts=list(ROOT.glob('*/*.pt'))
    for p in artifacts:
        assert gpu_audit.sha(p)==get(p.with_suffix('.json'))['sha256']
    assert gpu_audit.audit(ROOT)==get(ROOT/'confirmation.json')
    assert gpu_extra_audit.audit()==get(ROOT/'extra_audit.json')
    assert {name:gpu_fold_audit.check(name) for name in gpu_fold_audit.EXPECTED}==get(ROOT/'fold_check.json')
    assert {name:gpu_budget_audit.check(name) for name in ('za0','za1','za2','zb0','zb1','zb2')}==get(ROOT/'budget_check.json')
    assert {name:gpu_shift_audit.audit(name) for name in ('zf0','zf1','zf2')}==get(ROOT/'shift_check.json')
    return dict(windows=len(saved['queues']),checkpoints_in_git=len(artifacts),replay=check_replay())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable all checks')
    print(json.dumps(check(),indent=2))
