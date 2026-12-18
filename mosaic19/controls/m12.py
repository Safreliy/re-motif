"""DP6 using all 3072 equally weighted calibration tokens of the domain capture."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import torch
from .domain import TECH,BOOKS,KEYS,cost,digest,save,solve


def tensors(data):
    assert list(map(str,data['doc']))==[d for d in TECH+BOOKS for _ in range(256)]
    sig = hashlib.sha256()
    for k in KEYS:
        assert len(data[k])==3072
        sig.update(memoryview(data[k].contiguous().view(torch.uint8).numpy()))
    return [data[k] for k in KEYS[:4]],sig.hexdigest()


@torch.inference_mode()
def run():
    from mosaic19.model19 import load_experts
    torch.set_num_threads(1)
    root = Path('summaries')
    meta = root/'dp_calibration_m12.json'
    plan = root/'dp_plan_m12.json'
    rows = json.loads(meta.read_bytes()) if meta.exists() else {}
    old = json.loads((root/'dp_calibration_m8.json').read_bytes())
    for layer in range(40):
        key = str(layer)
        path = Path(f'data/domain/L{layer:02}_calibration.pt')
        sha = digest(path)
        assert sha==old[key]['calibration_sha256']
        if key not in rows or rows[key]['calibration_sha256']!=sha:
            data = torch.load(path,map_location='cpu',weights_only=True)
            assert data['layer']==layer
            items,subset_sha = tensors(data)
            ids = items[1]
            bits = solve(load_experts('model',layer,device='cuda'),{'m12':[v.cuda() for v in items]})['m12']
            assert sum(map(cost,bits))<=5440
            rows[key] = dict(bits=bits,counts=dict(Counter(bits)),n=len(ids),docs=TECH+BOOKS,
                             calibration_sha256=sha,original_sha256=old[key]['original_sha256'],
                             subset_sha256=subset_sha,dropped=int((torch.tensor(bits)[ids]==0).sum()),
                             payload=sum(cost(q)*49152+int(q>0) for q in bits))
            save(meta,rows)
            del items,data,ids
        save(plan,{k:r['bits'] for k,r in rows.items()})
        print(layer,rows[key]['payload'],flush=True)


if __name__=='__main__':
    run()
