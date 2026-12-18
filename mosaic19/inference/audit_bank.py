"""Cross-check mirrored summaries, without requiring CUDA or copying model data."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def rows(root):
    files = list(root.glob('packed_bank_L*_all_q4x*.json'))+list(root.glob('packed_bank_L*_b7_dp6.json'))+list(root.glob('packed_bank_L*_B7*.json'))
    for f in sorted(files):
        r = json.loads(f.read_bytes())
        cap = r.get('cap',0)
        base = f.stem.removesuffix(f'_cap{cap}')
        b = json.loads((root/(base.removeprefix('packed_')+'.json')).read_bytes())
        if cap:
            parent = json.loads((root/(base+'.json')).read_bytes())
            assert all(parent[key]==r[key] for key in ('bank_sha256','dev_sha256','payload','file_bytes'))
            assert 0 < r['active'] <= cap
        assert r.get('backing_bytes',r['payload']) == r['payload']
        params = b['args']
        k,h = params['k'],params['q4']
        assert params['s']==2 and params['rank']==0
        if params.get('dp6'):
            plan = json.loads((root/'dp_plan.json').read_bytes())[str(params['layer'])]
            assert sum(v>0 for v in plan)==k
            weights = sum(plan)*393216
            assert all(b['payload'].get(f'gate_q{v}',0)==plan.count(v)*131072*v for v in range(2,7))
            h = plan.count(4)
        else:
            weights = (3*k+h)*393216
        scales = k*49152
        gains = k*512*4
        edges = 256*2*(8+4)
        assert r['payload']==weights+scales+gains+edges
        assert r['file_bytes']==b['bytes']>=r['payload']
        assert r['bank_sha256']==b['sha256']
        assert r['dev_sha256']==b['inputs']['dev']['sha256']
        by_length = {t['tokens']:t for t in r['timings']}
        n = b['inputs']['dev']['tokens']
        run = by_length[n]
        for t in by_length.values():
            assert median(t['times'])==t['median_ms']
            assert all(math.isfinite(t[m]) for m in ('rel_l2','nmse','median_ms'))
        yield dict(kind='B7' if params.get('dp6') else 'B3',layer=params['layer'],k=k,q4=h,tokens=n,cap=cap,active=r.get('active'),
                   backing_bytes=r.get('backing_bytes'),weights=weights,scales=scales,
                   gains=gains,edges=edges,registered=r['payload'],file_bytes=r['file_bytes'],
                   ratio_file=805502976/r['file_bytes'],train_eval_nmse=b['trained']['moe_nmse'],
                   no_sharing=b['trained_no_sharing']['moe_nmse'],expanded_nmse=r['expanded_nmse'],
                   packed_nmse=run['nmse'],rel_l2=run['rel_l2'],one_ms=by_length[1]['median_ms'],
                   all_ms=run['median_ms'],peak_extra=run['extra_peak'],
                   bank_sha256=r['bank_sha256'],dev_sha256=r['dev_sha256'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    results = list(rows(p.parse_args().root))
    if not results:
        p.error('No paired summaries')
    writer = csv.DictWriter(sys.stdout,results[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
