"""Verify pre-test split, selection and evidence hashes on the merged tree."""
import hashlib
import json
from pathlib import Path

from .audit_selection import scores


def sha(blob):
    return hashlib.sha256(blob.replace(b'\r\n',b'\n')).hexdigest()


def validate(root):
    frozen = json.loads((root/'freeze.json').read_text())
    assert sha((root/'splits.json').read_bytes()) == frozen['splits_sha256']
    paths = {s:root/'raw'/s/'metrics.jsonl' for s in ('axialB','axialA','combo','tune')}
    for name, digest in frozen['validation'].items():
        raw = paths[name].read_bytes()
        if name=='axialB':
            raw += paths['axialA'].read_bytes()
        assert sha(raw) == digest, name
    rows = scores(list(paths.values()))
    assert len(rows)==37
    candidates = [(name,m) for _,m,_,name,method,scale,*_ in rows
                  if name!=('B','tile',16) and method=='transfer' and scale==1]
    primary = next(name for name,m in candidates if m<=480)
    secondary = next(name for name,m in candidates if m<=960 and name!=primary)
    expected = dict(primary=primary,secondary=secondary,base=('B','tile',16))
    for item in frozen['configs']:
        if item['role']=='ablation':
            continue
        name = (item['geometry'],item['address'],item['k'])
        assert expected.pop(item['role']) == name
        for method in ('transfer','random'):
            trials = [(score,scale) for score,_,_,n,me,scale,*_ in rows if (n,me)==(name,method)]
            assert sorted(s for _,s in trials)==[.25,.5,1.]
            assert item[method]==min(trials)[1]
    assert not expected
    manifest = root/'raw/confirm/manifest.json'
    if manifest.exists():
        m = json.loads(manifest.read_text())
        assert m['freeze_commit'].startswith('defd32d')
        assert sha((root/'freeze.json').read_bytes()) == m['freeze_sha256']
    print('Verified split, 1184 validation records, selection and scale grid')


if __name__=='__main__':
    validate(Path('docs/mosaic2'))
