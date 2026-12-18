"""Paired document bootstrap on the layer-zero replay. Technical and prose separately."""
import json,random,sys,csv,statistics
from pathlib import Path
p=Path(sys.argv[1])
data=json.loads(p.read_bytes())
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['domain','n_docs','metric','model','nmse','delta_vs_k192','lo95','hi95'])
for source in ('data','prose/data'):
    models={}
    for r in data['rows']:
        if r['source']==source:
            models.setdefault(r['model'],{})[r['doc']]=r
    docs=sorted(models['teacher'])
    rng=random.Random(1919)
    draws=[rng.choices(docs,k=len(docs)) for _ in range(10000)]
    for i,metric in enumerate(data['fields']):
        den={d:models['teacher'][d]['norm2'][i] for d in docs}
        denominators=[sum(den[d] for d in sample) for sample in draws]
        for key,rows in models.items():
            if key in ('teacher','repeat'): continue
            assert sorted(rows)==docs and all(rows[d]['token_sha']==models['teacher'][d]['token_sha'] for d in docs)
            delta={d:rows[d]['err2'][i]-models['k192'][d]['err2'][i] for d in docs}
            diffs=sorted(sum(delta[d] for d in s)/norm for s,norm in zip(draws,denominators))
            vals=[sum(r['err2'][i] for r in rows.values())/sum(den.values()),sum(delta.values())/sum(den.values()),diffs[249],diffs[9749]]
            out.writerow([source,len(docs),metric,key,*[f'{v:.9g}' for v in vals]])
