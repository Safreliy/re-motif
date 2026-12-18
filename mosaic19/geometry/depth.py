"""Pilot routing coverage across all captured layers, without reading tensors."""
import csv
import json
import math
import sys
from pathlib import Path


def rows(path):
    records = json.loads(path.read_text())
    for i in range(40):
        cal,dev = [next(r for r in records if r['layer']==i and r['split']==s)
                   for s in ('calibration','dev')]
        c,d = cal['counts'],dev['counts']
        assert len(c)==len(d)==256 and sum(c)==sum(d)==8192
        def js_pair(a,b):
            return sum(.5*x*math.log2(2*x/(a+b)) for x in (a,b) if x)
        yield dict(layer=i,cal_seen=sum(x>0 for x in c),dev_seen=sum(x>0 for x in d),
                   cal_lt8=sum(x<8 for x in c),dev_on_lt8=sum(y for x,y in zip(c,d) if x<8),
                   dev_unseen=sum(y for x,y in zip(c,d) if x==0),
                   js_bits=sum(js_pair(x,y) for x,y in zip(c,d))/sum(c))


if __name__=='__main__':
    data = list(rows(Path(sys.argv[1])/'teacher_all.json'))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
