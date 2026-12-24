"""Cross-check an independent C reload against original A decisions and B load."""
import json
import math
from pathlib import Path
from statistics import median
import sys
from .ledger import sha


def verify(log,ledger,audit):
    meta = json.loads(ledger.read_text())
    c = json.loads(audit.read_text())
    h,*_,final,end = map(json.loads,log.read_text().splitlines())
    assert sha(log)==meta['log_sha']==c['log_sha256']
    assert end['sha256']==meta['checkpoint_sha']==c['weight_sha256']
    assert h['cal_sha']==c['split_sha256']
    assert h['config']==meta['config']==c['config']
    n = sum(r['bytes'] for r in c['docs'])
    assert n==meta['cal_bytes']
    active = {(r['layer'],r['consumer'],r['group']):r for r in meta['edges']}
    assert len(active)==meta['selected']
    details,diffs = [],[]
    assert len(c['specialization_state'])==len(final['load'])==meta['config']['layers']
    for i,layer in enumerate(c['specialization_state']):
        assert layer['layer']==i
        hits = layer['route_hits']
        recorded = [round(2*n*v) for v in final['load'][i]]
        assert sum(hits)==sum(recorded)==2*n and len(hits)==len(recorded)==4
        diffs.append([x-y for x,y in zip(hits,recorded)])
        for edge in layer['edges']:
            consumer,group = divmod(edge['id'],12)
            assert consumer==edge['consumer'] and group==edge['group']
            before = active.pop((i,consumer,group))
            assert recorded[consumer]==before['cal_tokens']
            assert hits[consumer]==edge['selected_cal_tokens']>0
            gain = edge['gain_delta']
            assert gain!=0 and math.isfinite(gain)
            details.append(dict(layer=i,id=edge['id'],gain=gain,hits=hits[consumer],
                                hit_delta=diffs[i][consumer],opened=before['step']))
    assert not active
    values = [abs(e['gain']) for e in details]
    return dict(audit_sha=sha(audit),log_sha=sha(log),weight_sha=end['sha256'],
                masks_matched=len(details),abs_gain=[min(values),median(values),max(values)],
                cal_tokens=n,changed_edge_hits=sum(bool(r['hit_delta']) for r in details),
                route_diffs=diffs,max_abs_count_delta=max(abs(d) for row in diffs for d in row),
                contrasts_per_byte=sum(e['hits'] for e in details)/n,
                first_doc=c['disabled_first_document']['specialization'],edges=details)


if __name__=='__main__':
    data = verify(*map(Path,sys.argv[1:]))
    print(json.dumps(data,separators=(',',':'),allow_nan=False))
