"""Check integrity and optionally materialize a subset of the small research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def verify(path, dest=None, prefix=None):
    count=0
    with tarfile.open(path,'r:gz') as archive:
        files={m.name:m for m in archive if m.isfile()}
        manifests=[n for n in files if n.endswith('.manifest.json')]
        if not manifests:
            raise ValueError(f'No internal manifest in {path}')
        if len(manifests)!=1:
            raise ValueError('Expected one manifest')
        m=manifests[0]
        records=json.load(archive.extractfile(files[m]))
        expected={k for k,v in records.items() if v['included']}
        if set(files)!=(expected | {m}): raise ValueError(f'File list mismatch in {path}')
        for name,member in files.items():
            if name==m: continue
            data=archive.extractfile(member).read()
            record=records[name]
            if len(data)!=record['bytes'] or hashlib.sha256(data).hexdigest()!=record['sha256']:
                raise ValueError(f'Invalid payload {name}')
            if dest is not None and (not prefix or name.startswith(prefix)):
                target=dest/name
                if not target.resolve().is_relative_to(dest.resolve()) or target.is_symlink():
                    raise ValueError(f'Unsafe destination {name}')
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():
                    if target.read_bytes()!=data:
                        raise FileExistsError(target)
                else:
                    with target.open('xb') as f: f.write(data)
            count+=1
    return count,len(records)-count


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',type=Path,nargs='+')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--prefix')
    args=parser.parse_args()
    for path in args.files:
        included,references=verify(path,args.out,args.prefix)
        print(path,included,'verified,',references,'external references')
