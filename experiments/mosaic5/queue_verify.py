"""Transport and consistency checks. Run in runs/ before archive transfer."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from queue_stages import digest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(name):
    root=Path(name)
    spec=json.loads(root.with_suffix('.plan').read_bytes())
    marker=json.loads(root.with_suffix('.done').read_bytes())
    assert marker['code']==0 and marker['sha256']==sha(root.with_suffix('.plan'))
    env=json.loads(root.with_suffix('.env.json').read_bytes())
    assert env['deterministic'] and env['cudnn_deterministic']
    assert env['cublas']==':4096:8' and not any(env['tf32'])
    if name.startswith('t'):
        expected=json.loads(Path('stages.json').read_bytes())[name]
        assert expected['sha256']==digest(spec['jobs'])
        assert spec['freeze_commit'] and spec['test_sha256']
    if 'expected_sha' in spec:
        lock=json.loads(Path('b50.lock.json').read_bytes())
        for k,h in spec['expected_sha'].items():
            assert h==lock[k]
            if k.endswith('.py'):
                assert env['files'][k]==h
    pairs={}
    count=0
    for job in spec['jobs']:
        rec=root/(job['id']+'.json')
        z=rec.with_suffix('.npz')
        row=json.loads(rec.read_bytes())
        assert all(row[k]==v for k,v in job.items()),job['id']
        if job['method']=='source':
            assert row['pt_sha']==sha(rec.with_suffix('.pt'))
            continue
        assert row['npz_sha']==sha(z)
        with np.load(z) as data:
            scores=data['logits']
            assert scores.dtype==np.float32 and np.isfinite(scores).all()
            assert np.array_equal(data['pred'],scores.argmax(1))
            assert row['correct']==int((data['pred']==data['y']).sum())
            assert row['logits_sha']==hashlib.sha256(scores.tobytes()).hexdigest()
            assert row['n']==len(scores)==len(data['example_id'])
            count+=len(scores)
            key=(job['bank'],job['task'],job['k'],job['support'])
            ids=(data['support_id'].tobytes(),data['example_id'].tobytes(),data['y'].tobytes())
            assert pairs.setdefault(key,ids)==ids
            if job['method'] in ('static','frequency','local_static','local_frequency'):
                schedule=tuple(row[k] for k in ('head_sha','sampled_sha','aug_sha'))
                assert pairs.setdefault(key+('schedule',),schedule)==schedule
            if job.get('epochs'):
                sampled=data['sampled_id']
                support=data['support_id']
                assert np.array_equal(np.sort(sampled.ravel()[:len(support)]),np.sort(support))
                assert row['sampled_id_sha']==hashlib.sha256(sampled.tobytes()).hexdigest()
                assert row['n_unique']==len(support)==np.unique(sampled).size
                assert row['complete_passes']==sampled.size//len(support)
            if job.get('finish'):
                assert len(data['route_history'])==job['steps']//4
    assert len(list(root.glob('*.json')))==len(spec['jobs'])
    print(name,len(spec['jobs']),'rows,',count,'predictions verified')

if __name__=='__main__':
    for item in sys.argv[1:]:
        verify(item)
