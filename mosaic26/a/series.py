"""Compact cal-only diagnostics for signed main-series logs."""
import json
from pathlib import Path
import sys
from statistics import mean
from .ledger import audit,sha
from .drift import drift


def run(log,frozen,*,expected_steps=16000,expected_scale=38):
    h,*rows,end = map(json.loads,log.read_text().splitlines())
    args,cfg = h['args'],h['config']
    receipt = log.parent/'gpu.receipt.json'
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert r['status']=='passed' and r['returncode']==0
        assert r['outputs_sha256']['out/'+log.name]==sha(log)
        assert r['outputs_sha256']['out/'+log.with_suffix('.pt').name]==end['sha256']
    hashes = json.loads(frozen.read_text())
    assert all(h[k]==hashes[k] for k in ('train_sha','cal_sha'))
    assert all(v==hashes['code'][k] for k,v in h['code'].items())
    assert (int(args['steps']),int(args['batch']),int(args['length']),int(args['docs']))==(expected_steps,32,256,64)
    assert cfg["scale"]==expected_scale and cfg['reuse'] and cfg['layers']==10 and cfg['d']==512
    assert cfg['kind'] in ('spec','mid','tree','full')
    curve = {}
    for entry in rows:
        if 'restart' in entry:
            curve = {k:v for k,v in curve.items() if k<=entry['restart']}
        elif 'step' in entry:
            assert len(entry['docs'])==64 and abs(mean(entry['docs'])-entry['cal'])<1e-10
            assert entry['tokens']==8192*entry['step']
            curve[entry['step']] = entry['cal']
    assert sorted(curve)==[5]+list(range(1000,expected_steps,1000))+[expected_steps]
    summary = dict(config=cfg,seed=int(args['seed']),log_sha=sha(log),
                   checkpoint_sha=end['sha256'],params=h['params'],curve=curve)
    if cfg['halves']:
        ledger = audit(log,hashes)
        changes = drift(log,frozen)
        edges = ledger['edges']
        summary.update({k:ledger[k] for k in ('selected','unseen','tree_selected','distinct_consumers',
                                             'active_contrasts_per_byte')})
        summary.update(stage_top=[r['still_top'] for r in changes['stages']],
                       final_by_stage=changes['stages'][-1]['by_opening_stage'],
                       zero_scores=changes['zeros'],
                       min_hits=min(r['cal_tokens'] for r in edges),max_hits=max(r['cal_tokens'] for r in edges),
                       ids=[[e['accept'] for e in ledger['events'] if e['layer']==layer]
                            for layer in range(cfg['layers'])])
    return summary


def compare(a,b):
    assert a['seed']==b['seed']
    diff = {i:v-b['curve'][i] for i,v in a['curve'].items()}
    return dict(steps=diff,before_opening=max(abs(diff[i]) for i in (5,1000,2000)),
                early=mean(diff[i] for i in range(3000,7000,1000)),
                late=mean(diff[i] for i in range(13000,17000,1000)))


if __name__=='__main__':
    frozen = Path(sys.argv[1])
    runs = {p.parent.name:run(p,frozen) for p in map(Path,sys.argv[2:])}
    assert len(runs)==len(sys.argv)-2
    comparisons = {}
    for k,a in runs.items():
        cfg = a['config']
        if cfg['transfer'] or not cfg['halves']:
            continue
        for other,b in runs.items():
            base = b['config']
            if base['transfer'] or a['seed']!=b['seed']:
                continue
            if (cfg['kind'],base['kind']) in [('spec','mid'),('full','tree')]:
                assert cfg['link']==base['link'] and cfg['depth']==base['depth']
                comparisons[k+' minus '+other] = compare(a,b)
    print(json.dumps(dict(runs=runs,comparisons=comparisons),separators=(',',':'),allow_nan=False))
