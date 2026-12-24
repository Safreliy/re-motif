"""Verify a cal-only Spec25 control without admitting it to the selection ledger."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .ledger import read, replay, require
from .ingest import verify_outputs

B = Path(__file__).resolve().parent
SPEC = B/'main/main-spec-25/spec-25.jsonl'


def compare(rows):
    reference = list(map(json.loads, SPEC.read_bytes().splitlines()))
    read(SPEC)
    marker = rows[-1]
    require(marker['diagnostic_complete'] is True and marker['selected']==120
            and marker['nonzero_deltas']==0 and marker['sha']==rows[-2]['sha256'], 'diagnostic footer')
    code = json.loads((B/'check_control.json').read_text())['control_code']
    clean = []
    for row in rows[:-1]:
        if 'config' in row:
            require(row['diagnostic']=='spec25_zero_delta_cal_only', 'diagnostic tag')
            require(row['initial_sha']==row['reference_initial_sha'] and
                    len(bytes.fromhex(row['initial_sha']))==32, 'initial weights')
            require(row['code']['mosaic26.a.control']==code,'unverified control code')
            row = dict(row,code={k:v for k,v in row['code'].items() if k!='mosaic26.a.control'})
            require(row['config']==reference[0]['config'] and row['args']['seed']=='25',
                    'not paired Spec25')
        clean.append(row)
    # Apply the frozen trainer checks to a temporary view only.
    with TemporaryDirectory() as tmp:
        view=Path(tmp)/'spec-25.jsonl'
        view.write_text('\n'.join(map(json.dumps,clean)))
        read(view)
    a,ea,*_=replay(reference)
    b,eb,*_=replay(clean)
    diffs=[]
    for x,y in zip(a,b,strict=True):
        require(x['step']==y['step'] and x['lr']==y['lr'],'trajectory')
        diffs.append(dict(step=x['step'],spec_minus_closed=x['cal']-y['cal'],
                          train_delta=x['train']-y['train'],norm_delta=x['norm']-y['norm'],
                          changed_docs=sum(u!=v for u,v in zip(x['docs'],y['docs'],strict=True)),
                          max_load=max(abs(u-v) for a,b in zip(x['load'],y['load'],strict=True)
                                       for u,v in zip(a,b,strict=True)),
                          max_doc=max(abs(u-v) for u,v in zip(x['docs'],y['docs'],strict=True)),
                          changed=[k for k in ('train','norm','docs','load','cal') if x[k]!=y[k]]))
    edits=[]
    for x,y in zip(ea,eb,strict=True):
        require((x['step'],x['layer'])==(y['step'],y['layer']),'edit order')
        edits.append(dict(step=x['step'],layer=x['layer'],same_scores=x['scores']==y['scores'],
                          same_choice=set(x['added'])==set(y['added']),
                          same_rank=sorted(range(48),key=x['scores'].__getitem__)==
                                    sorted(range(48),key=y['scores'].__getitem__),
                          max_score_delta=max(abs(u-v) for u,v in zip(x['scores'],y['scores'],strict=True)),
                          overlap=len(set(x['active'])&set(y['active']))))
    exact=all(not r['changed'] for r in diffs[:3]) and all(
        r['same_scores'] and r['same_choice'] for r in edits[:10])
    return dict(initial_sha=rows[0]['initial_sha'],checkpoint=marker['sha'],
                early_exact=exact,trajectory=diffs,edits=edits,reported_nonzero=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',type=Path)
    job=parser.parse_args().job
    log=job/'spec-25.jsonl'
    raw=log.read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    digest=sha256(raw).hexdigest()
    verify_outputs(log,job/'gpu.receipt.json',job/'job.json',digest,rows[-2]['sha256'])
    print(json.dumps(dict(log_sha=digest,**compare(rows)),indent=2))
