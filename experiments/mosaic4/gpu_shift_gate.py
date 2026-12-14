"""Only stage approved shift comparisons after clean replay completion."""
import hashlib
import json
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    end=min(time.time()+2700,read('runner.json')['deadline']-1200)
    while not Path('ze0.done').is_file():
        if time.time()>=end or Path('STOP').exists() or list(Path('.').glob('*.failed')):
            raise RuntimeError('No verified clean replay')
        time.sleep(.5)
    assert read('ze0.done')['sha256']==hashlib.sha256(Path('ze0.plan').read_bytes()).hexdigest()
    assert read('ze0.done')['code']==0
    recap=read('ze0/prefix.json')
    assert recap['records']==1100 and recap['answers']==1680000 and recap['content_diffs']==[]
    for i in range(1100):
        row=read(f'ze0/{i:05d}.json')
        assert not row['differences'] and all(a==b for a,b in row['fields'].values())
    paths=[Path(f'zf{i}.ready') for i in range(3)]
    for p in paths:
        assert read(p)['prefix']==dict(root=p.stem)
        assert not p.with_suffix('.plan').exists()
    for p in paths:
        p.rename(p.with_suffix('.plan'))
    print('Source-only four-shift comparison released')


if __name__=='__main__':
    main()
