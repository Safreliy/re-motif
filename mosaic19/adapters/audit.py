"""Audit K64 S2 L00 payloads and energy ratios from the mirror using stdlib."""
import csv
import json
import math
import sys
from pathlib import Path


def audit(root):
    b = json.loads((root/'bank_L00_K064_S2_R0.json').read_text())
    frozen = 3*64*512*2048*2+256*2*8+256*2*4
    assert frozen==sum(b['payload'].values())
    for file in sorted(root.glob('D00*.jsonl')):
        meta,cache,*rows = map(json.loads,file.read_text().splitlines())
        assert meta['sha'][meta['options']['bank']]==b['sha256']
        assert len(rows)==14 and cache['mode']=='cache'
        for s in ('train','dev'):
            assert b['inputs'][s]['sha256'] in meta['sha'].values()
        for r in rows:
            m = r['mode']
            assert set(r['dev_doc'])==set(b['inputs']['dev']['docs'])
            a,c,d,e = map(sum,zip(*r['dev_doc'].values()))
            x,y = r['dev_relative_l2']
            assert math.isclose(x*x,a/d) and math.isclose(y*y,c/e)
            if m=='fixed':
                assert max(abs(x*x-b['trained']['expert_nmse']),abs(y*y-b['trained']['moe_nmse']))<.0002
            extra = r['rank']*(4096 if m=='adapter' else 2560)
            assert r['bytes']==frozen+4*extra
            assert r['trainable']==(0 if m in ('fixed','greedy','random') else extra+512)
            assert r['projected']==40*r['trainable']
            yield [meta['options']['seed'],m,r['rank'],r['trainable'],r['projected'],r['bytes'],
                   x,y,*[v[1] for v in r['delta_ci']],r['fit_s'],r['allocated'],r['reserved']]


if __name__=='__main__':
    records = list(audit(Path(sys.argv[1])))
    assert records
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('seed mode rank trainable x40 bytes expert_l2 moe_l2 delta_lo delta_hi fit_s allocated reserved'.split())
    writer.writerows(records)
