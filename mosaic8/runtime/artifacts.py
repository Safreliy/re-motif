"""Record local checkpoints, selected adapters and ordered indexes without copying weights."""
import argparse
import json
from pathlib import Path
from .archive import digest


def inventory(lock):
    files={}
    def add(kind,p,expected=None):
        if not p.is_file():
            raise FileNotFoundError(p)
        key=p.as_posix()
        if key not in files:
            files[key]=dict(kind=kind,bytes=p.stat().st_size,sha256=digest(p))
        if expected is not None and files[key]['sha256']!=expected:
            raise ValueError('unexpected hash '+key)

    for name,sha in lock['base_files'].items():
        add('source',Path('../bge-m3')/name,sha)
    for name,sha in lock['files'].items():
        p=Path(name)
        if p.suffix in ('.pt','.npz','.npy','.u16'):
            add('selected',p,sha)
    for domain in ('pg','fiqa'):
        for meta in (Path('cache')/domain).glob('*.json'):
            cfg=json.loads(meta.read_text(encoding='utf8'))
            add('base_matrix',meta.with_suffix('.npy'),cfg['sha256'])
            prefix=meta.with_suffix('.pt')
            if prefix.is_file():
                add('prefix',prefix)
    for folder in ('ab/b/deploy','ab/b/kd808/best/deploy','ab/b/switch/deploy',
                   'd5_models','ddeploy_models'):
        if not Path(folder).is_dir():
            raise FileNotFoundError(folder)
        for p in Path(folder).rglob('*'):
            if p.is_file():
                add('standalone',p)
    for folder in ('cache/reindex','cache/test-rebuilt'):
        for meta in Path(folder).glob('*/*/map.json'):
            record=json.loads(meta.read_text(encoding='utf8'))
            add('mapped_matrix',meta.with_name('docs.npy'),record['rebuilt']['sha256'])
            add('provenance',meta)
            add('adapter',Path(record['map_path']),record['map_sha256'])
    return files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lock',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    record=dict(root=str(Path.cwd()),lock_sha256=digest(args.lock),
                files=inventory(json.loads(args.lock.read_text(encoding='utf8'))))
    with args.out.open('x',encoding='utf8') as f:
        json.dump(record,f,indent=2,sort_keys=True)
    print(len(record['files']),'files verified')
