"""CPU-only signatures from already recorded models, without opening prediction arrays."""
import hashlib
from pathlib import Path
import json
import numpy as np
import torch
from trainer import tensor_sha,sha
from queue_runner import save


def signatures(p):
    row=json.loads(p.with_suffix('.json').read_bytes())
    assert sha(p)==row['pt_sha']
    ck=torch.load(p,map_location='cpu',weights_only=True)
    weights=ck['state']
    hard=ck['hard']
    st=[(k,tensor_sha(v)) for k,v in weights.items()]
    return dict(final_sha=hashlib.sha256(json.dumps(st).encode()).hexdigest(),
        hard_id_sha=hashlib.sha256(np.asarray(hard['ids'],dtype=np.uint8).tobytes()).hexdigest(),
        final_head_sha=hashlib.sha256(b''.join(weights[k].contiguous().numpy().tobytes()
                                               for k in ('head.weight','head.bias'))).hexdigest(),
        routes_sha=tensor_sha(weights['routes']),
        map_sha=hashlib.sha256(json.dumps(hard,sort_keys=True).encode()).hexdigest(),
        pt_sha=row['pt_sha'])


if __name__=='__main__':
    torch.set_num_threads(1)
    result={}
    for branch in ['b50']+['t100m'+str(i) for i in range(5)]:
        for p in sorted(Path(branch).glob('*.pt')):
            result[p.stem]=signatures(p)
    assert len(result)==560
    save(Path('reference-signatures.json'),result)
