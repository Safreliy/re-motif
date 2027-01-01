"""Q11 A panel construction, CPU only. Output tokens to private temporary staging."""
import collections, hashlib, json, re, sys, unicodedata
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

def sha(x):
    return hashlib.sha256(x).hexdigest()

def norm(line):
    return ' '.join(unicodedata.normalize('NFKC',line).casefold().split())

def signature(line):
    return sha(norm(line).encode())

def grams(ids,k):
    # Rolling uint64 fingerprint. Collisions only make the exclusion stricter.
    a = ids.astype(np.uint64)
    h = np.zeros(len(a)-k+1,np.uint64)
    for j in range(k):
        h *= 1000003
        h += a[j:j+len(h)]
    return h.tolist()

def documents(source):
    title = None
    lines = []
    for batch in pq.ParquetFile(source).iter_batches(columns=['text']):
        for line in batch['text'].to_pylist():
            s = line.strip()
            if re.fullmatch(r'= [^=].*[^=] =',s):
                if title:
                    yield title,''.join(lines).strip()
                title,lines = s,[]
            elif title and not (s.startswith('=') and s.endswith('=')):
                lines.append(line)
    # Ignore both open shard boundaries.

def build(stage):
    source = Path('data/wikitext-103-raw-v1/train-00000-of-00002.parquet')
    tok = Path('data/Qwen3-0.6B/tokenizer.json')
    fit = Path('data/fit')
    raw = (fit/'fit.i32').read_bytes()
    off = (fit/'fit.offsets.json').read_bytes()
    hashes = [sha(x) for x in (source.read_bytes(),tok.read_bytes(),raw,off)]
    assert hashes == ['74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212',
                      'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
                      '2764bca2e6da286a319a838ebdb31c349b47d535e2041a71ef4af6a7671e8f69',
                      '883005cdd15ebeabb982766cb4d9be5a55f12bf5d0a874087286ae22d4b9e043']
    tokenizer = Tokenizer.from_file(str(tok))
    titles,bodies,short,long = set(),set(),set(),set()
    def add(title,body,ids):
        titles.add(signature(title))
        bodies.add(signature(body))
        short.update(grams(ids,8))
        long.update(grams(ids,16))
    offsets = json.loads(off)
    for l,r in zip(offsets,offsets[1:]):
        ids = np.frombuffer(raw,'<i4',r-l,4*l)
        lines = tokenizer.decode(ids.tolist(),skip_special_tokens=False).splitlines()
        add(lines[0],' '.join(x for x in lines[1:] if not x.strip().startswith('=')),ids)
    items = list(documents(source))
    seen = collections.Counter(signature(x) for x,_ in items)
    docs,excluded,payload = [],[],bytearray()
    for i in sorted(range(len(items)), key=lambda j: sha(f'Q11/A/v1/{j}'.encode())):
        title,body = items[i]
        if signature(title) in titles:
            why = 'title'
        elif seen[signature(title)]>1:
            why = 'duplicate_heading'
        elif len(body)<100:
            why = 'heading_or_stub'
        elif signature(body) in bodies:
            why = 'body'
        else:
            ids = np.array(tokenizer.encode(body,add_special_tokens=False).ids,dtype='<i4')
            assert ids.min()>=0 and ids.max()<151936 and len(ids)>=16
            overlap = sum(g in short for g in grams(ids,8))/(len(ids)-7)
            if any(g in long for g in grams(ids,16)):
                why = '16gram'
            elif overlap >= .02:
                why = '8gram'
            else:
                add(title,body,ids)
                docs.append(dict(id=i,title_sha=signature(title),body_sha=signature(body),
                                 tokens=len(ids),sha=sha(ids.tobytes()),fraction8=overlap))
                payload.extend(ids.tobytes())
                if len(docs)==128:
                    break
                continue
        excluded.append([i,why])
    assert len(docs)==128
    stage.mkdir(exist_ok=True)
    (stage/'panel.i32').write_bytes(payload)
    print(len(items),len(payload),sha(payload),collections.Counter(x[1] for x in excluded))
    (stage/'panel.json').write_bytes((json.dumps(dict(inputs=hashes,candidates=len(items),docs=docs,
        excluded=excluded,sha=sha(payload)),indent=1)+'\n').encode())

if __name__=='__main__':
    build(Path(sys.argv[1]))
