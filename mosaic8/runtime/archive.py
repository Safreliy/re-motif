"""Export small experiment files and hashed references to local checkpoints."""
from pathlib import Path
import sys, hashlib, json, tarfile
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): h.update(block)
    return h.hexdigest()
def export(name,paths):
    manifest={}
    with tarfile.open(name+'.tar.gz','w:gz',compresslevel=4) as tar:
        for root in map(Path,paths):
            if not root.exists(): raise FileNotFoundError(root)
            for p in sorted(root.rglob('*') if root.is_dir() else [root]):
                if not p.is_file() or '__pycache__' in p.parts:continue
                size=p.stat().st_size
                include=(p.suffix in ('.json','.jsonl') or
                         size<2_100_000 and (p.suffix!='.npy' or p.name=='order.npy'))
                manifest[p.as_posix()]=dict(bytes=size,sha256=digest(p),included=include)
                if include:tar.add(p,arcname=p.as_posix())
        meta=Path(name+'.manifest.json')
        meta.write_text(json.dumps(manifest,indent=1))
        tar.add(meta)
    print(len(manifest),Path(name+'.tar.gz').stat().st_size)
if __name__=='__main__':export(sys.argv[1],sys.argv[2:])
