"""Same hash set as the original network evaluation, paired by document."""
import json
import sys
from pathlib import Path
from mosaic19.protocol.bootstrap import paired


def compare(root):
    ablate = json.loads((root/'network_ablate.json').read_bytes())
    ref = json.loads((root/'network_full176.json').read_bytes())
    assert ablate['sha256']==ref['sha256'] and len(ref['sha256'])==40
    for name,run,reference in [('technical',ablate,ref),('prose',ablate['prose'],ref['prose'])]:
        docs = {r['id']:r for r in reference['rows']}
        assert len(docs)==len(run['rows'])
        for start,count in ([(0,4),(4,13),(0,17)] if name=="technical" else [(0,4)]):
            rows = []
            for r in sorted(run['rows'],key=lambda x:x['id'])[start:start+count]:
                other = docs[r['id']]
                assert other['token_sha256']==r['token_sha256']
                a,b = (r['metrics'][k] for k in ('drop_noncenters','bank40'))
                assert b==other['metrics']['bank40']
                assert a['targets']==b['targets']==255
                rows.append(dict(id=r['id'],domain=r['domain'],targets=255,
                                 nll_t=a['nll'],nll_s=b['nll'],kl=b['kl_sum']-a['kl_sum']))
            p = paired(rows)
            yield dict(group=name,start=start,count=count,**p['point'],ci=p['ci95']['growth_pct'],
                       delta_teacher_kl=sum(r['kl'] for r in rows)/(255*count))


if __name__=='__main__':
    print(json.dumps(list(compare(Path(sys.argv[1]))),indent=2))
