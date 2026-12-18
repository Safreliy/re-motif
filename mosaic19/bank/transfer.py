"""Independent check of ordered L00 replay, diagnostic only."""
import csv
import json
import sys
from .analyze import paired


def compare(data):
    strata={'pilot':('data',0,4),'extra':('data',4,17),
            'full':('data',0,17),'prose':('prose/data',0,4)}
    for label,(source,low,high) in strata.items():
        rows={}
        for item in data['rows']:
            if item['source']==source:
                bucket=rows.setdefault(item['model'],{})
                assert item['doc'] not in bucket
                bucket[item['doc']]=item
        ids=sorted(rows['teacher'])[low:high]
        assert len(ids)==high-low
        for doc in ids:
            for model in ('repeat','k176','k192'):
                for key in ('token_sha','n','norm2'):
                    assert rows[model][doc][key]==rows['teacher'][doc][key]
            assert max(rows['repeat'][doc]['err2'])==0
        for i,field in enumerate(data['fields']):
            def values(model):
                return {k:[rows[model][k]['err2'][i],rows[model][k]['norm2'][i]] for k in ids}
            a,b=values('k176'),values('k192')
            norm=sum(v[1] for v in a.values())
            x,y=[sum(v[0] for v in d.values())/norm for d in (a,b)]
            lo,hi=paired(b,a,index=0)
            yield dict(stratum=label,field=field,docs=len(ids),k176=x,k192=y,delta=x-y,
                       lo=lo,hi=hi,wins176=sum(a[k][0]<b[k][0] for k in ids))


if __name__=='__main__':
    with open(sys.argv[1],encoding='utf8') as f:
        rows=list(compare(json.load(f)))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
