"""Reconcile p10 with a27 before reproducing source training. Run in runs/."""
import json
from pathlib import Path
import numpy as np

def compare():
    files=sorted(Path('p10').glob('*.json'))
    assert len(files)==72
    for f in files:
        orig=Path('a27')/f.name
        a,b=[json.loads(t.read_bytes()) for t in (orig,f)]
        for k in ('map_sha','sampled_sha','aug_sha','head_sha'):
            assert a[k]==b[k],(k,f)
        with np.load(orig.with_suffix('.npz')) as x, np.load(f.with_suffix('.npz')) as y:
            for k in ('support_id','example_id','pred','logits'):
                assert np.array_equal(x[k],y[k]),(k,f)
    print('72 windows identical to a27 over 54000 predictions')
if __name__=='__main__':
    compare()
