"""Queue entry. Run in trainer directory with model/ and diagnostics/ on sys.path."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from diagnostics import measure
from diagnostics.capture import capture, test_codec


def smoke():
    from model import build
    # Synthetic signals only, no CIFAR, no training.
    x = torch.linspace(-2, 2, 3*3072, device='cuda').view(3,3,32,32)
    y = torch.arange(3, device=x.device)
    results = []
    for inner in ('silu', 'identity'):
        m = build(dict(width=8, levels=3, inner=inner), 100).to(x.device)
        m.add_task('c', 3, 42)
        m.train()
        snapshot = [v.clone() for v in m.state_dict().values()]
        with torch.inference_mode():
            d = measure(m, x, y, 'c', full=True)
        assert all(layer.training for layer in m.modules())
        assert all(torch.equal(v, w) for v,w in zip(snapshot, m.state_dict().values()))
        assert all(p.grad is None for p in m.parameters())
        assert not m.intervene and m.trace is None
        assert len(d['calls']) == 12
        a = max(row['affine'] for row in d['calls'])
        j = max(row['jacobian'] for row in d['calls'])
        gap = max(row['max_gap'] for row in d['calls'])
        assert gap < 1e-4 and d['interpreter']['max_abs'] < 1e-4, (gap, d['interpreter'])
        if inner == 'identity':
            assert max(a,j) < 1e-5, (a,j)
            assert all(r['rms'] == 0 for r in d['effects'] if r['operation']=='identity')
        else:
            assert min(a,j)>1e-3, (a,j)
        results.append(dict(inner=inner, affine=a, jacobian=j, gap=gap,
                            codec=test_codec(m,x,'c'), null=d['interpreter'], effects=len(d['effects'])))
    return results


def diagnose(job,archive):
    from trainer import load_example
    start = time.monotonic()
    path, task = job['path'], job['task']
    m,x,y,ids = load_example(path,task)
    result = measure(m,x,y,task,full=job.get('full', False))
    if hasattr(ids, 'tolist'):
        ids = ids.tolist()
    if job.get('trace', False):
        result['trace'] = capture(m,x,y,ids,task,result,archive)
    result.update(ids=ids, path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  seconds=time.monotonic()-start)
    return result


def main(plan):
    if plan.stem == 'smoke' and not plan.exists():
        print(json.dumps(smoke()))
        return
    cfg = json.loads(plan.read_text(encoding='utf-8-sig'))
    out = plan.with_suffix('.json')
    if out == plan:
        raise ValueError('use a .plan extension, not .json')
    result = {}
    if cfg.get('smoke'):
        result['smoke'] = smoke()
    result['jobs'] = []
    for index,job in enumerate(cfg.get('jobs', [])):
        rec = diagnose(job, out.with_name(f'{out.stem}-{index}.mv6'))
        result['jobs'].append(rec)
        print(rec['path'], rec['task'], len(rec['calls']), rec['seconds'], flush=True)
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, separators=(',',':'), allow_nan=False), encoding='utf8')
    tmp.replace(out)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
