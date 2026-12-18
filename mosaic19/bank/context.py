"""K176 vs K192 sensitivity to history, paired by book, L00 dev only."""
import csv
import json
import sys
from itertools import product
from statistics import mean


def compare(rows):
    by_doc={}
    for r in rows:
        if not r['start']:
            assert r['history']==r['reset'] and r['overlap']==1
            continue
        by_doc.setdefault(r['doc'],[]).append(r)
    assert len(by_doc)==4
    for group in by_doc.values():
        assert sorted(r['start'] for r in group)==[256,1024,2048,3072,4096]

    def calc(docs):
        sample=[r for doc in docs for r in by_doc[doc]]
        out=dict(overlap=mean(r['overlap'] for r in sample))
        for k in ('176','192'):
            for s in ('history','reset'):
                out[k+s]=sum(r[s][k]['err2'] for r in sample)/sum(r[s]['norm2'] for r in sample)
                out[k+s+'_omitted']=mean(r[s][k]['omitted_p'] for r in sample)
            for suffix in ('','_omitted'):
                out[k+'_change'+suffix]=out[k+'history'+suffix]-out[k+'reset'+suffix]
        for suffix in ('','_omitted'):
            out['difference'+suffix]=out['176_change'+suffix]-out['192_change'+suffix]
        return out

    draws=[calc(seq) for seq in product(by_doc,repeat=4)]
    for key,point in calc(by_doc).items():
        values=sorted(d[key] for d in draws)
        yield [key,point,values[6],values[-7],*(calc([doc])[key] for doc in sorted(by_doc))]


if __name__=='__main__':
    with open(sys.argv[1],encoding='utf8') as f:
        data=json.load(f)['rows']
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['metric','estimate','lo95','hi95',*sorted({r['doc'] for r in data})])
    writer.writerows(compare(data))
