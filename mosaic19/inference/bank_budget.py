"""Audit deployed bank candidates from mirrored manifests, before runtime allocation."""
from collections import Counter
from pathlib import Path
import json
import sys
from .network_audit import resolve


def audit(root, manifest, *extra):
    roots = (root,*extra)
    entries = json.loads(resolve(roots,manifest).read_bytes())
    assert set(entries)==set(map(str,range(40)))
    captures = {(r['layer'],r['split']):r for r in json.loads(resolve(roots,'teacher_all.json').read_bytes())}
    total = Counter()
    for i in range(40):
        entry = entries[str(i)]
        stem = Path(entry['path'].replace(chr(92),'/')).stem
        assert stem.startswith(f'L{i:02}_')
        bank = json.loads(resolve(roots,f'bank_{stem}.json').read_bytes())
        assert bank['args']['layer']==i and bank['sha256']==entry['sha256']
        for key in ('train','calibration','dev'):
            assert bank['inputs'][key]['sha256']==captures[i,key]['sha256']
        k = bank['args']['k']
        fields = bank['payload']
        assert len(bank['ids'])==len(bank['coef'])==256
        assert all(len(a)==len(c)==2 and min(a)>=0 and max(a)<k for a,c in zip(bank['ids'],bank['coef']))
        total['two_links'] += sum(all(v!=0 for v in c) for c in bank['coef'])
        assert fields['ids']==256*2*8 and fields['coef']==256*2*4 and fields['gain']==k*512*4
        for key,val in fields.items():
            total['codes' if '_q' in key else 'scales' if '_s' in key else key] += val
        for part in ('gate','up','down'):
            sizes = [fields.get(f'{part}_s{b}',0) for b in range(2,7)]
            assert sum(sizes)==k*512*2048//128*2
            for b,n in enumerate(sizes,2):
                assert fields.get(f'{part}_q{b}',0)==n*8*b
        assert sum(fields.values())==entry['payload']<=entry['bytes']==bank['bytes']
        total['payload'] += entry['payload']
        total['files'] += entry['bytes']
    total['overhead'] = total['files']-total['payload']
    total['routed_ratio_files'] = 32220119040/total['files']
    total['expected_cuda_dense4_ple1'] = total['payload']+58649112+256+2796027904*66//128+2880064512
    return total


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:])),indent=2))
