"""Offline consistency checks on frozen weights, initialization, pairing and GPU logs."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def digest(file):
    return hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def main():
    root = Path('docs/mosaic2')
    raw = root/'raw'
    confirm = raw/'confirm'
    bench = raw/'bench'
    manifest = json.loads((bench/'manifest.json').read_text())
    assert manifest['benchmark_hash']==digest(Path(__file__).with_name('bench.py'))
    assert manifest['source_hash']==digest(confirm/'metrics.jsonl')
    checkpoints = {}
    groups = defaultdict(dict)
    for path in [confirm/'source.jsonl',confirm/'metrics.jsonl']:
        rows = list(map(json.loads,path.read_text().splitlines()))
        for row in rows:
            name = row['checkpoint']
            if name not in checkpoints:
                checkpoints[name] = json.loads((root/name).read_text())
            ck = checkpoints[name]
            assert ck['map_seeds'][row['task']]==row['map_seed']
            assert ck['programs'][row['task']]==row['program_id']
            assert ck['odd_residual'] < 1e-6
            assert ck['seconds']==row['seconds']>0
            assert ck['peak_bytes']==row['peak_bytes']>0
            assert len(ck['trace'])==5 and ck['trace'][-1]['i']==row['updates']-1
            if row['phase']=='test':
                key = tuple(row[k] for k in ('geometry','address','bank_seed','W','L'))
                if row['task']==0:
                    groups[key][row['method']] = ck
                if row['method'] in ('transfer','matched'):
                    assert ck['bank']==checkpoints[row['source']]['bank']
    assert len(rows)==12480 and len(checkpoints)==55+390
    paired = 0
    for methods in groups.values():
        ref = methods['transfer']
        for ck in methods.values():
            if ck['initial_indices'] is not None:
                assert ck['initial_indices']==ref['initial_indices']
        if 'random' not in methods:
            continue
        paired += 1
        a,b,c,d = [methods[m]['bank'][0] for m in ('transfer','random','rms','shuffle')]
        for trained,init,rms in zip(a,b,c):
            assert math.isclose(math.hypot(*trained),math.hypot(*rms),rel_tol=1e-6)
            ratio = math.hypot(*rms)/math.hypot(*init)
            assert all(math.isclose(x*ratio,y,rel_tol=1e-6) for x,y in zip(init,rms))
        assert all(sorted(x)==sorted(y) for x,y in zip(zip(*a),zip(*d)))
    assert paired==45
    rows = list(map(json.loads,(bench/'bench.jsonl').read_text().splitlines()))
    assert len(rows)==len({(r['checkpoint'],r['engine'],r['batch']) for r in rows})==126
    for r in rows:
        assert r['checkpoint'] in checkpoints
        assert len(r['times_us'])==manifest['rounds'] and min(r['times_us'])>0
        assert 0 < r['extra_bytes'] <= r['peak_bytes']
        assert statistics.median(r['times_us'])==r['median_us']
        assert abs(r['nmse']-r['measured_nmse']) < 1e-5
    print('OK',len(checkpoints),'checkpoints,',paired,'paired groups,',len(rows),'benchmarks')


if __name__=='__main__':
    main()
