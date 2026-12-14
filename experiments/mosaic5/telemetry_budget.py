"""Wall-clock extrapolation from completed validation jobs; never reads target rows."""
import json,sys,statistics
from pathlib import Path

def forecast(root):
    def rows(plan):
        for f in (root/plan).glob('*.json'):
            r=json.loads(f.read_bytes())
            if r.get('method')=='source' or r.get('split')=='validation':
                yield r
    costs={}
    def add(name,items,n):
        values=list(items)
        costs[name]=dict(count=n,observed=len(values),median_s=statistics.median(values),
                         total_s=n*statistics.median(values))
    a14=list(rows('a14'))
    add('source',[r['seconds'] for r in a14 if r['method']=='source' and r['first_step']==0],20)
    aug=[r['seconds'] for r in a14 if r.get('aug') and r.get('steps')==160 and not r.get('fixed')]
    add('confirm',aug,120)
    add('matrix',aug,540)
    add('fixed',[r['seconds'] for r in a14 if r.get('aug') and r.get('fixed')],135)
    controls=list(rows('p07'))
    for method in sorted({r['method'] for r in controls}):
        add(method,[r['seconds'] for r in controls if r['method']==method],135)
    total=sum(x['total_s'] for x in costs.values())
    test=total-costs['source']['total_s']-costs['confirm']['total_s']
    return dict(costs=costs,total_min=total/60,test_min=test/60,with_20_percent_min=total/50,
                test_with_20_percent_min=test/50)

if __name__=='__main__':
    print(json.dumps(forecast(Path(sys.argv[1])),indent=1))
