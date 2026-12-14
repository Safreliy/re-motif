"""Independently match support-only reruns to raw K100 adaptation histories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def modal(h):
    counts = np.stack([(h == k).sum(0) for k in range(1 + int(h.max()))])
    best = counts.max(0)
    candidate = np.zeros_like(h[0])
    # Overwrite at every occurrence of a frequency winner, in time order.
    for step in h:
        eligible = np.take_along_axis(counts, step[None], axis=0)[0] == best
        candidate[eligible] = step[eligible]
    return candidate, int(((counts == best).sum(0) > 1).sum())


def audit(root):
    totals = {'original': Counter(), 'retrained': Counter()}
    lock = read(root/'b50.lock.json')
    by_seed = []
    for seed in range(5):
        group = 'original' if seed < 3 else 'retrained'
        origin = 'b50' if seed < 3 else f'r0{seed}'
        matched = []
        for path in sorted((root/f'r0{seed}').glob('s_*.json')):
            check = read(path)
            original = read(root/'b50'/path.name)
            assert check['bank'] == original['bank'] == seed
            assert check['steps'] == 3000 and check['first_step'] == 0
            for key in ('pt_sha','map_sha','final_sha','head_sha','sampled_sha','aug_sha'):
                assert original[key] == check[key], (path, key)
            matched.append(path.stem)
        assert len(matched) == 4
        stats = Counter()
        bank_paths = set()
        for path in sorted((root/f'r1{seed}').glob('*_100_*.json')):
            v = read(path)
            raw = root/f't100m{seed}'/path.name
            t = read(raw)
            assert v['bank'] == t['bank'] == seed
            expected = origin + '/' + Path(t['source']).name
            assert v['source'] == expected
            bank_paths.add(expected)
            assert v['source_sha'] == lock[t['source']] == read((root/expected).with_suffix('.json'))['pt_sha']
            for key in ('pt_sha','head_sha','sampled_sha','aug_sha','map_sha','window',
                        'level_change','train_loss','train_acc','method','support','task'):
                assert v[key] == t[key], (path, key)
            with np.load(raw.with_suffix('.npz')) as bundle:
                # Only route choices. No query image, label or prediction needed.
                h = bundle['route_history'].astype('uint8')
            assert h.shape == (40,6,64,4)
            assert digest(h.tobytes()) == v['route_history_sha']
            candidate, ties = modal(h)
            assert digest(candidate.tobytes()) == v['hard_id_sha']
            stats.update(ties=ties, last_differs=int((candidate != h[-1]).sum()),
                         slots=candidate.size, history=h.size, maps=1)
        assert stats['maps'] == 108 and len(bank_paths) == 4
        totals[group].update(stats)
        by_seed.append(dict(seed=seed, used=origin, source_repeats_matched=matched, **stats))
    return dict(by_origin=totals, by_seed=by_seed)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path)
    print(json.dumps(audit(p.parse_args().runs), indent=2))
