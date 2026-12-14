"""Verify the operator archive and recompute derived JSON tables. No GPU or raw images."""
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OP = ROOT/'docs/mosaic3/operator'
CODE = ROOT/'experiments/mosaic3'

TABLES = [
    ('operator_audit','ledger',[]), ('direct_audit','direct-comparison',[]),
    ('direct_rms','direct-rms-results',['--audit']), ('scale_val','scale-val-results',['--audit']),
    ('discrete_val','discrete-val-results',['--audit']), ('idx_bank','idx-bank-results',['--audit']),
    ('sparse_summary','sparse-summary',[]), ('perf_gpu','performance',[]),
    ('telemetry_gpu','telemetry',[]),
]


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O so embedded integrity assertions are evaluated.')
    lines = (OP/'SHA256SUMS').read_text().splitlines()
    manifest = {}
    for line in lines:
        ref, rel = line.split('  ',1)
        assert rel not in manifest
        path = (ROOT/rel).resolve()
        assert path.is_relative_to(OP) or path.is_relative_to(CODE)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref,rel
        manifest[rel]=ref
    print('Verified SHA-256',len(manifest),flush=True)
    for script,table,options in TABLES:
        actual = subprocess.check_output([sys.executable,'-B',str(CODE/(script+'.py')),*options],
                                         cwd=ROOT,timeout=240)
        expected=(OP/(table+'.json')).read_bytes()
        assert json.loads(actual)==json.loads(expected),table
        print('Recomputed',table,flush=True)

    checked=0
    for filename in ('latency','latency-head'):
        with gzip.open(OP/(filename+'.json.gz')) as f:
            run=json.load(f)
        assert run['count']==100 and len(run['measurements'])==32
        for block in run['measurements'].values():
            assert not any(block['changed'].values())
            for key,samples in block['samples_us'].items():
                assert len(samples)==100 and min(samples)>0
                assert statistics.median(samples)==block['median_us'][key]
                assert sorted(samples)[94]==block['p95_us'][key]
                checked+=1
        if filename=='latency-head':
            assert len(run['linear_check'])==400
            assert not any(x['changed'] for x in run['linear_check'].values())
    print('Recomputed latency medians and p95',checked)
    with gzip.open(OP/'replay-all.json.gz') as f:
        replay=json.load(f)
    with gzip.open(OP/'main/logs.jsonl.gz') as f:
        hashes={r['id']:r['pred_hash'] for r in map(json.loads,f)
                if r['phase']=='test' and r['shot']==20}
    assert len(hashes)==1600 and hashes==replay['prediction_sha256'] and not replay['mismatch']
    print('Verified RTX replay hashes',len(hashes))


if __name__=='__main__':
    verify()
