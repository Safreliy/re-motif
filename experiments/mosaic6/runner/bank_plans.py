"""Pre-freeze source jobs. Identical job format for all additional seeds."""
from pathlib import Path
import hashlib, sys, json
from zipfile import ZipFile, ZIP_DEFLATED

DEPENDENCIES=['source.py','data.py','controls.py','queue_runner.py',
              'protocol/__init__.py','model/__init__.py','model/retention.py']

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def banks(seed,extra=False):
    kinds=('plain','deep','untied') if extra else ('identity','silu')
    prefix=('es' if extra else 'ms')+f'{seed:02}'
    jobs=[dict(name=f'{prefix}/{kind}{seed}',config=dict(inner=kind,width=64),seed=seed,batch=256,steps=2000)
          for kind in kinds]
    return prefix+'.plan',json.dumps(dict(entry='source.py',jobs=jobs),separators=(',',':')).encode()

def pack(dest,start=0,end=20,extra=False):
    dest=Path(dest)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(dest,'w',compression=ZIP_DEFLATED) as z:
        for seed in range(start,end):
            key,raw=banks(seed,extra)
            z.writestr(key,raw)

def activate(bundle,lock):
    release=json.loads(Path(lock).read_bytes())
    for name in DEPENDENCIES:
        assert digest(Path(name).read_bytes())==release['sources'][name],name
    with ZipFile(bundle) as z:
        for name in z.namelist():
            path=Path(name)
            raw=z.read(name)
            assert path.name==name and digest(raw)==release['plans'][name]
            if path.exists():
                assert path.read_bytes()==raw
                continue
            tmp=path.with_suffix('.ready')
            tmp.write_bytes(raw)
            tmp.replace(path)

if __name__=='__main__':
    if sys.argv[1]=='pack':
        pack(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif sys.argv[1]=='activate':
        activate(*sys.argv[2:])
    elif sys.argv[1]=='lock':
        remote=json.loads(Path(sys.argv[2]).read_bytes())
        plans=dict(banks(s) for s in range(20))
        Path(sys.argv[3]).write_text(json.dumps(dict(
            sources={name:remote[name] for name in DEPENDENCIES},
            plans={name:digest(raw) for name,raw in plans.items()}),indent=2))
