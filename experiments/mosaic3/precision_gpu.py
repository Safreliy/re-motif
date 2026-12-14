"""Compare reconstructed RTX predictions and exact forward margins."""
import decimal
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import precision
import recount


def audit(main, single, replay):
    single = json.loads(single.read_bytes())
    hashes = json.loads(gzip.decompress(replay.read_bytes()))['prediction_sha256']
    rows = {r['id']:r for r in recount.read_jobs(main) if r['phase']=='test' and r['shot']==20}
    assert len(hashes)==1600 and hashes=={k:r['pred_hash'] for k,r in rows.items()}
    keys = [precision.KEY[:-2]+str(t) for t in range(16,20)]
    res = single['results']
    assert single['ids']==[rows[k]['query']['ids_hash'] for k in keys]
    assert res['original']['pred_hash']==[hashes[k] for k in keys]
    net = next(m for m in recount.read_jobs(main/'models.jsonl.gz') if m['id']==precision.KEY)
    decimal.getcontext().prec = 60
    out = dict(matches=len(hashes),query=precision.QUERY_ID,rtx_gap=res['original']['gap'])
    for key in ('pooled','cpu_pooled'):
        scores = precision.precise(net,[decimal.Decimal(float(x)) for x in single[key]])
        out[key] = dict(logits=scores.tolist(),pred=int(scores.argmax()),
                        gap=float(scores[2]-scores[0]))
        if key=='pooled':
            out['max_logit_error'] = {k:float(np.abs(scores-np.array(v['logits'])).max())
                                      for k,v in res.items() if k!='host_pool'}
    return out


if __name__=='__main__':
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
