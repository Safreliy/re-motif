"""Validate a completed mirror against recorded SHA and paired split identity."""
from pathlib import Path
import json,hashlib,sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('scratch/mirror')
registry={r['path']:r for r in map(json.loads,(root/'registry.jsonl').read_bytes().splitlines())}
available={}
skip=[]
for f in sorted(root.glob('teacher_*.json')):
    if f.name not in {'teacher_pilot.json','teacher_early.json','teacher_all.json','teacher_middle.json','teacher_first.json'}:
        continue
    for row in json.loads(f.read_bytes()):
        key=(row['layer'],row['split'])
        assert row['identity_max_abs']==0 and row['tokens']*8==sum(row['counts'])
        if key in available:
            assert row['sha256']==available[key],(f,key)
        available[key]=row['sha256']
        path=f'data/L{key[0]:02}_{key[1]}.pt'
        if path in registry: assert registry[path]['sha256']==available[key]
for f in sorted(root.glob('bank_L*_all_q4x*.json')):
    x=json.loads(f.read_bytes())
    for split,r in x['inputs'].items():
        key=(x['args']['layer'],split)
        assert available[key]==r['sha256'],(f,key)
    entry=registry.get(x['path'])
    if entry: assert entry['sha256']==x['sha256'] and entry['bytes']==x['bytes']
    else: skip.append(f.name)
    check=root/('packed_'+f.name)
    if check.exists():
        pack=json.loads(check.read_bytes())
        assert pack['bank_sha256']==x['sha256'] and pack['dev_sha256']==x['inputs']['dev']['sha256']
print('Agreed layer/split pairs:',len(available),'newer than registry:',len(skip))
