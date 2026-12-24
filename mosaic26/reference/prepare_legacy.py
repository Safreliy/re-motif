"""Supply WikiText-103 raw train shard 0 as train.parquet in output directory."""
import hashlib, json, sys
from pathlib import Path
import pyarrow.parquet as pq

def sha(b):
    return hashlib.sha256(b).hexdigest()

def articles(path):
    body = []
    for batch in pq.ParquetFile(path).iter_batches(4096, use_threads=False):
        for line in batch.column(0).to_pylist():
            if line.startswith(" = ") and not line.startswith(" = ="):
                if body:
                    yield body
                body = []
            if line:
                body.append(line)

root = Path(sys.argv[1])
raw = root/'train.parquet'
assert sha(raw.read_bytes()) == '74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212'
seen = set()
docs = {s:[] for s in ('train','cal','test')}
streams = {s:bytearray() for s in docs}
for lines in articles(raw):
    b = ''.join(lines).encode()
    if len(b)<4097:
        continue
    ids = {sha(b' '.join(x.lower().split())) for x in (b,lines[0].encode(),b[:4097])}
    if ids & seen:
        continue
    seen.update(ids)
    bucket = int(sha(b' '.join(b.lower().split())),16)%100
    s = ('test','cal')[bucket] if bucket<2 else 'train'
    if s!='train':
        if len(docs[s])>=64:
            continue
        b = b[:4097]
    elif len(streams[s])+len(b)>128*2**20:
        continue
    docs[s].append([sha(b),len(b)])
    streams[s].extend(b)
    if len(streams['train'])>127*2**20 and min(map(len,docs.values()))>=64:
        break
for s,b in streams.items():
    print(s,len(docs[s]),len(b),sha(b))
    (root/(s+'.bin')).write_bytes(b)
    (root/(s+'.json')).write_text(json.dumps(dict(sha256=sha(b),docs=docs[s])))
(root/'tiny.bin').write_bytes(streams['train'][:262144])
