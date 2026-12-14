"""Export hard IDs for the registered validation stability audit, without queries."""
import hashlib,json
from pathlib import Path
import sys
import numpy as np
import torch

def export(plan):
    assert plan in ('a22','p10','p12')
    values={}
    for rowpath in sorted(Path(plan).glob('*.json')):
        r=json.loads(rowpath.read_bytes())
        if r['method']=='source':
            continue
        assert r['split']=='validation' and r['task'] in ('c10','c11')
        path=rowpath.with_suffix('.pt')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['pt_sha']
        hard=torch.load(path,map_location='cpu',weights_only=True)['hard']
        assert hashlib.sha256(json.dumps(hard,sort_keys=True).encode()).hexdigest()==r['map_sha']
        values[r['id']]=np.asarray(hard['ids'],dtype=np.uint8)
        assert values[r['id']].shape==(6,64,4)
    assert len(values)==(144 if plan=='p12' else 72)
    np.savez_compressed(plan+'.hard.npz',**values)
    print(plan,len(values))

if __name__=='__main__':
    torch.set_num_threads(1)
    for item in sys.argv[1:]:
        export(item)
