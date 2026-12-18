"""Reconcile pilot page hashes against the LFS-verified shard."""
import json, hashlib
from pathlib import Path
f=Path('model/model-00032-of-00033.safetensors')
expected=next(x['lfs']['sha256'] for x in json.loads(Path('meta.json').read_bytes())['siblings'] if x['rfilename']==f.name)
pages=json.loads(Path('summaries/targeted.json').read_bytes())
assert pages
with f.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
    for a,b,d in pages:
        stream.seek(a)
        assert hashlib.sha256(stream.read(b-a)).hexdigest()==d
Path('summaries/verified_pages.json').write_text(json.dumps(dict(lfs_sha256=expected,pages=len(pages),bytes=sum(b-a for a,b,d in pages))))
