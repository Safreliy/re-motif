"""Replay the A ledger and check fixed-weight FP32 contrasts from local Git."""
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from .series import run

E = 'd91c6e3:mosaic26/e/metrics/'
B = '25d6326:mosaic26/b/'


def read(ref):
    return subprocess.check_output(['git', 'show', ref])


def digest(data):
    return sha256(data).hexdigest()


def packet(folder, file):
    prefix = E + folder + '/'
    receipt = json.loads(read(prefix+'gpu.receipt.json'))
    job = read(prefix+'job.json')
    assert receipt['status']=='passed' and receipt['returncode']==0
    assert receipt['manifest_sha256']==digest(job)
    assert receipt['argv']==json.loads(job)['argv']
    data = read(prefix+file)
    assert receipt['outputs_sha256'][('' if file=='probe.json' else 'out/')+file]==digest(data)
    return data, receipt


def probe(data, model, cal):
    p = json.loads(data)
    assert p['code']==digest(read(B+'probe.py'))
    assert p['weights']==model['checkpoint_sha'] and p['config']==model['config']
    assert (p['precision'],p['docs'],len(p['base']),p['cal_sha'])==('fp32',16,16,cal)
    def docs(key):
        row = p['changes'][key]
        assert len(row['docs'])==16 and abs(mean(row['docs'])-row['mean'])<2e-6
        return row['docs']
    a = docs('drop_a')
    off = [x-y for x,y in zip(docs('drop_both_and_a'),docs('drop_both'))]
    interaction = [x-y for x,y in zip(a,off)]
    return dict(probe_sha=digest(data),with_tree=mean(a),without_tree=mean(off),
                interaction=mean(interaction),negative=sum(x<0 for x in interaction),
                article_sd=stdev(interaction))


def main(frozen):
    cal = json.loads(frozen.read_text())['cal_sha']
    runs, effects = {}, {}
    for seed in (25,26,27):
        baseline = json.loads(Path(__file__).with_name(f'series{seed}.json').read_text())['runs'][f'main-abc-{seed}']
        if seed==25:
            effects['sum25']=probe(read(B+'probes/abc25.json'),baseline,cal)
        for variant in (['unaligned','residual','32','48'] if seed==25 else ['unaligned','residual']):
            scale = int(variant) if variant.isdigit() else 38
            folder = f'scale-main-abc{scale}-25' if scale!=38 else f'main-abc-{variant}-{seed}'
            file = f'full-{seed}.jsonl'
            data, receipt = packet(folder,file)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/file
                path.write_bytes(data)
                path.with_name('gpu.receipt.json').write_text(json.dumps(receipt))
                r = run(path,frozen,expected_scale=scale)
            expected = dict(baseline['config'],scale=scale)
            if variant=='unaligned':
                expected['transfer']='shared'
            if variant=='residual':
                expected['link']='residual'
            assert r['seed']==seed and r['config']==expected and r['selected']==120
            row = runs[folder]={k:r[k] for k in ('params','log_sha','checkpoint_sha','selected','unseen','tree_selected','distinct_consumers')}
            row['cal']=r['curve'][16000]
            if scale==38:
                row['minus_sum_aligned']=row['cal']-baseline['curve']['16000']
            if variant=='residual':
                raw, pr = packet(f'b-probe-residual-{seed}','probe.json')
                assert receipt['manifest_sha256'] in pr['argv']
                effects[f'residual{seed}']=probe(raw,r,cal)
    stats = {}
    for k in ('with_tree','without_tree','interaction'):
        vals = [effects[f'residual{s}'][k] for s in (25,26,27)]
        stats[k]=dict(avg=mean(vals),seed_sd=stdev(vals))
    print(json.dumps(dict(training_bf16=runs,fixed_fp32=effects,residual_fp32=stats),indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
