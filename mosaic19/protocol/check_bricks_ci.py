"""Reconcile archived Monte Carlo CI with exact empirical bootstrap on four documents."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import sys


def verify(root):
    x = (root/'bricks_L20_w4.json').read_bytes()
    y = (root/'controls_L20_adaptive_dev.jsonl').read_bytes()
    a = json.loads(x)
    b, = [r for r in map(json.loads,y.splitlines()) if r['method']=='energy']
    w = a['variants']['shared']['metrics']['dev']['ridge']['docs']
    q = b['docs']
    keys = sorted(w)
    if len(keys)!=4 or set(w)!=set(q) or b['sha256']!=a['inputs_sha256']['dev']:
        raise ValueError('incompatible dev data')
    def original(draw):
        return sum(w[i][2]-q[i][2] for i in draw)/sum(w[i][3] for i in draw)
    def separate(draw):
        def ratio(z):
            return sum(z[i][2] for i in draw)/sum(z[i][3] for i in draw)
        return ratio(w)-ratio(q)
    rng = random.Random(1919)
    mc = sorted(original(rng.choices(keys,k=4)) for _ in range(2000))
    def exact(fn):
        values = sorted(fn(draw) for draw in product(keys,repeat=4))
        return [values[6],values[249]]
    return dict(brick_summary_sha256=sha256(x).hexdigest(),controls_sha256=sha256(y).hexdigest(),
                dev_sha256=b['sha256'],docs=keys,delta=separate(keys),
                original_mc=[mc[49],mc[1949]],exact_common=exact(original),
                exact_separate=exact(separate),
                max_denominator_rel=max(abs(w[i][3]/q[i][3]-1) for i in keys))


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
