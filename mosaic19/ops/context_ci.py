import csv,json,random,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_bytes())['rows']
docs=sorted({r['doc'] for r in rows})
assert len(docs)==4 and len(rows)==24
def measure(k,mode,selected):
    return sum(r[mode][k]['err2'] for r in selected)/sum(r[mode]['norm2'] for r in selected)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['k','start','history','reset','delta','lo95','hi95','route_overlap','mass_excluded_history','mass_excluded_reset'])
for k in ('176','192'):
    for start in [0,256,1024,2048,3072,4096,'all_nonzero']:
        part=[r for r in rows if (r['start']>0 if isinstance(start,str) else r['start']==start)]
        groups=[[r for r in part if r['doc']==d] for d in docs]
        hist,reset=[measure(k,m,part) for m in ['history','reset']]
        rng=random.Random(1919)
        samples=[]
        for _ in range(10000):
            subset=[r for group in rng.choices(groups,k=len(groups)) for r in group]
            samples.append(measure(k,'history',subset)-measure(k,'reset',subset))
        samples.sort()
        out=[hist,reset,hist-reset,samples[249],samples[9749],sum(r['overlap'] for r in part)/len(part)]
        out.extend(sum(r[m][k]['omitted_p'] for r in part)/len(part) for m in ('history','reset'))
        w.writerow([k,start,*[round(v,8) for v in out]])
