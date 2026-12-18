"""Pair Drefine with D00 from the same checkpoint, documents and seeds."""
import csv
import itertools
import json
import math
from pathlib import Path
import sys


def verify(old,new):
    for seed in (1901,1902,1903):
        path = old/('D00.jsonl' if seed==1901 else f'D00_{seed}.jsonl')
        meta,_,base,_,static,dyn,lora,*_ = map(json.loads,path.read_bytes().splitlines())
        r = json.loads((new/f'Drefine_{seed}.json').read_bytes())
        assert r['seed']==meta['options']['seed']==seed and r['sha']==meta['sha']
        assert r['fixed']==base['dev_relative_l2'] and r['bytes']==base['bytes']==402659328
        assert r['trainable']==3*64*512*2048+512
        assert r['static_initial_loss']==static['train_loss'][0][1]
        assert abs(r['static_initial_loss']-r['train_loss'][0][1])<.0001
        docs = sorted(base['dev_doc'])
        assert len(docs)==4
        def rel(row,ids,j=1):
            a = row['dev_doc']
            return math.sqrt(sum(a[i][j] for i in ids)/sum(a[i][j+2] for i in ids))
        for name,item in [('fixed',base),('static',static),('dynamic10',dyn),('lora10',lora),('refine',r)]:
            assert sorted(item['dev_doc'])==docs
            assert all(base['dev_doc'][i][2:]==item['dev_doc'][i][2:] for i in docs)
            assert all(math.isclose(rel(item,docs,j),item['dev_relative_l2'][j]) for j in (0,1))
            dist = sorted(rel(item,t)-rel(base,t) for t in itertools.product(docs,repeat=4))
            yield [seed,name,item['trainable'],item['bytes'],*item['dev_relative_l2'],
                   dist[6],dist[249],item['fit_s'],item['allocated'],item['reserved']]


if __name__=='__main__':
    rows = list(verify(*map(Path,sys.argv[1:])))
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('seed mode trainable bytes expert_L2 moe_L2 delta_lo delta_hi fit_s allocated reserved'.split())
    out.writerows(rows)
