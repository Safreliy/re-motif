"""Recount train validation predictions under fixed RGB and position interventions."""
from collections import defaultdict
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'


def recount(root=ROOT):
    source=json.loads((root/'z50/prefix.json').read_bytes())
    within,across=source['within'],source['across']
    assert sorted(within)==sorted(across)==list(range(64))
    assert all(i//16==j//16 for i,j in enumerate(within))
    moved=sum(i//16!=j//16 for i,j in enumerate(across))
    assert moved>0
    groups=defaultdict(list)
    keys=set()
    for row in source['rows']:
        path=Path(row['checkpoint'])
        assert path.parent.name in ('a01','f02','h02') and str(path) not in keys
        keys.add(str(path))
        base=json.loads((root/path.with_suffix('.json')).read_bytes())
        assert row['replay_diff']==0 and row['n']==1250 and row['k']==100
        assert base['correct']==row['correct'] and base['split']=='validation'
        for field in ('within','across','rb','gray'):
            result=row[field]
            pred=result['pred']
            assert len(pred)==len(base['pred'])==row['n']
            assert all(0<=v<5 for v in pred)
            assert sum(v==j//250 for j,v in enumerate(pred))==result['correct']
            assert sum(a!=b for a,b in zip(base['pred'],pred))==result['changed']
        groups[path.parent.name,row['method']].append(row)
    assert len(keys)==156
    out=[]
    for (folder,method),rows in sorted(groups.items()):
        n=sum(r['n'] for r in rows)
        ref=sum(r['correct'] for r in rows)
        for name in ('within','across','rb','gray'):
            hits=sum(r[name]['correct'] for r in rows)
            changed=sum(r[name]['changed'] for r in rows)
            out.append(dict(folder=folder,method=method,intervention=name,count=len(rows),n=n,
                            accuracy=hits/n,baseline=ref/n,delta_pp=100*(hits-ref)/n,
                            changed_fraction=changed/n,changed=changed,
                            max_feature_error=max(r[name]['max_feature_error'] for r in rows),
                            max_logit_error=max(r[name]['max_logit_error'] for r in rows)))
    return dict(within=within,across=across,moved_across=moved,results=out)


if __name__=='__main__':
    (ROOT/'invariance.json').write_text(json.dumps(recount(),indent=2)+'\n')
