"""Inventory small artifacts and link verified model files to downloader attestations."""
import hashlib,json,re,os,time
from pathlib import Path
out=Path('summaries/registry.jsonl')
meta=json.loads(Path('meta.json').read_bytes())
verified={}
for line in Path('host.log').read_text(errors='replace').splitlines():
    m=re.fullmatch(r'verified ([\w./-]+) (\d+) ([a-f0-9]{64})',line)
    if m: verified[m[1]]=(int(m[2]),m[3])
seen=set()
with out.with_suffix('.tmp').open('w') as h:
    for root in ['model','mosaic19','data','queue','runs','summaries','prose/data','prose/summaries']:
        for p in sorted(Path(root).rglob('*')):
            if not p.is_file() or p.suffix in {'.tmp','.partial','.log','.pid'} or p==out: continue
            st=p.stat()
            alias=st.st_ino in seen
            seen.add(st.st_ino)
            size=st.st_size
            kind='hashed'
            if root=='model' and p.name!='tokenizer.json':
                key=p.relative_to(root).as_posix()
                assert verified[key][0]==size
                sha=verified[key][1]
                kind='verified_download'
            else:
                with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
            print(json.dumps(dict(path=p.as_posix(),bytes=size,sha256=sha,alias=alias,kind=kind,mtime=st.st_mtime)),file=h)
out.with_suffix('.tmp').replace(out)
