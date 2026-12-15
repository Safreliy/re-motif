"""Freeze all selected inputs before joining test labels. Run in the GPU working directory."""
import json, datetime, argparse, os
from pathlib import Path
from mosaic8.runtime.archive import digest

PROTOCOL='6c4af6ef332f2ad3ef6085353e569017de80368faf8358e78052dac10ce342ce'
REVISION='5617a9f61b028005a4858fdac845db406aefb181'

def checked(path):
    p=Path(path)
    if not p.is_file() or p.is_absolute() or '..' in p.parts or not p.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError(f'expected a file in the working directory: {p}')
    return p.as_posix()

def fingerprint(path):
    p=Path(path)
    before=p.stat()
    sha=digest(p)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError(f'file changed while hashing: {p}')
    return sha

def inputs(selection):
    paths={'PROTOCOL.md'}
    for root in ['mosaic8','data']:
        for p in Path(root).rglob('*'):
            if p.suffix in ('.py','.json','.jsonl','.csv','.tsv','.md') and 'results' not in p.parts:
                if 'labeled' in p.name or p.name=='pg-qrels.jsonl':
                    raise RuntimeError(f'Unexpected label file {p}')
                paths.add(checked(p))
    for d in ['pg','fiqa']:
        for subset in ('docs','train','dev','test'):
            paths.add(checked(f'data/{d}/{subset}.jsonl'))
            for ext in ('npy','json'):
                paths.add(checked(f'cache/{d}/{subset}.{ext}'))
    variants=selection['variants']
    if not variants or len({v['id'] for v in variants})!=len(variants):
        raise ValueError('empty or duplicate variant id')
    for variant in variants:
        if not variant['domains'] or not variant['comparison']:
            raise ValueError('missing comparison or domain')
        for file in variant['inputs']:
            paths.add(checked(file))
    for p in selection.get('additional',[]):
        paths.add(checked(p))
    return sorted(paths)

def build(selection,base):
    files={p:fingerprint(p) for p in inputs(selection)}
    if files['PROTOCOL.md']!=PROTOCOL:
        raise ValueError('incorrect preregistration')
    for d in ('pg','fiqa'):
        for split in ('docs','train','dev','test'):
            path=f'cache/{d}/{split}'
            meta=json.loads(Path(path+'.json').read_text())
            if files[path+'.npy']!=meta['sha256']:
                raise ValueError('index hash mismatch '+path)
            import hashlib
            h=hashlib.sha256()
            with open(f'data/{d}/{split}.jsonl',encoding='utf8') as f:
                for r in map(json.loads,f):
                    h.update(json.dumps([r['id'],r['text']],ensure_ascii=False).encode())
            if meta['config']['sha_text']!=h.hexdigest():
                raise ValueError('row mismatch '+path)
    model={p.name:fingerprint(p) for p in sorted(base.iterdir()) if p.is_file()}
    if not {'pytorch_model.bin','tokenizer.json','config.json'}<=model.keys():
        raise ValueError('model files missing')
    return {**selection,'model_revision':REVISION,'base_files':model,'files':files,
            'protocol_sha256':PROTOCOL,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('selection',type=Path)
    ap.add_argument('--base',type=Path,default=Path('../bge-m3'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    lock=build(json.loads(args.selection.read_text(encoding='utf8')),args.base)
    data=json.dumps(lock,ensure_ascii=False,sort_keys=True,indent=2).encode('utf8')
    with args.out.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    print(args.out,digest(args.out),len(lock['files']))

if __name__=='__main__': main()
