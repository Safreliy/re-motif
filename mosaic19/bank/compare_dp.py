"""Pair packed B7 with independent DP6 measurement on identical held-out documents."""
import csv
import json
import sys
from pathlib import Path
from .diagonal import compare
from .analyze import paired,FP8


def evaluate(path):
    log=json.loads(path.read_text(encoding='utf8'))
    result=compare(log)
    layer=log['args']['layer']
    suffix='' if Path(log['args']['data'])==Path('data/full') else '_pilot'
    with (path.parent/f'controls_L{layer:02}_allocate{suffix}_dev.jsonl').open(encoding='utf8') as f:
        ref,=[r for r in map(json.loads,f) if r['method']=='dp6']
    assert ref['sha256']==log['inputs']['dev']['sha256']
    assert ref['calibration_sha256']==log['inputs']['calibration']['sha256']
    assert ref['n']==log['inputs']['dev']['tokens']
    bits=ref['bits']
    assert log['centers']==sorted((i for i,q in enumerate(bits) if q),key=lambda i:-bits[i])
    assert result['payload']==ref['bytes']-256+len(log['centers'])*2048+6144
    assert result['payload']<=log['bytes']<=FP8//3
    docs={str(i):ref['docs'][key] for i,key in enumerate(log['inputs']['dev']['docs'])}
    lo,hi=paired(docs,log['trained']['docs'])
    return dict(result,dp6=ref['moe_nmse'],decoded=log['quant_pruned']['moe_nmse'],
                delta_dp6=result['moe_shared']-ref['moe_nmse'],lo_dp6=lo,hi_dp6=hi,
                dp_bytes=ref['bytes'],serialized=log['bytes'],ratio=FP8/log['bytes'],
                sha256=log['sha256'])


if __name__=='__main__':
    rows=[evaluate(p) for p in sorted(Path(sys.argv[1]).glob('bank_*_b7*_dp6.json'))]
    if not rows:
        raise SystemExit('missing B7 data')
    out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
