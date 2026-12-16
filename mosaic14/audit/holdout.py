"""Independent, read-only verification of XIV holdout. No model, no text export."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, rule):
    if not ok:
        raise ValueError(rule)


def byte_vocab(tokenizer):
    # Invert GPT-2 byte-level encoding independently of Tokenizer.decode.
    chars = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    missing = iter(range(256, 512))
    table = {chr(i if i in chars else next(missing)): i for i in range(256)}
    vocab = json.loads(tokenizer.read_bytes())['model']['vocab']
    require(len(vocab) == 4096 and vocab['<|doc|>'] == 0, 'vocabulary')
    return {i: bytes(table[c] for c in s) for s, i in vocab.items()}


def normalized(s):
    return digest(' '.join(unicodedata.normalize('NFKC', s).casefold().split()).encode())


def documents(root, split, vocab):
    offsets = np.fromfile(root / (split + '.idx'), dtype='<i8')
    ids = np.memmap(root / (split + '.bin'), dtype='<u2', mode='r')
    require(offsets[0] == 0 and offsets[-1] == len(ids) and np.all(np.diff(offsets) >= 2),
            split + ' offsets')
    for left, right in zip(offsets[:-1], offsets[1:]):
        require(ids[left] == 0, 'missing boundary')
        data = ids[left+1:right]
        raw = b''.join(map(vocab.__getitem__, data.tolist()))
        s = raw.decode()
        title, body = s.split('\n', 1)
        require(title.startswith('= ') and title.endswith(' ='), 'article heading')
        yield dict(normalized=normalized(s), body=normalized(body), bpe=digest(data.tobytes()),
                   sha256=digest(raw), title=normalized(title), n_tokens=len(data))


def source_hashes(path):
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        rows = (s for batch in pq.ParquetFile(path).iter_batches(columns=['text'])
                for s in batch.column(0).to_pylist())
    else:
        rows = path.open(encoding='utf8')
    article = None
    for s in rows:
        line = s.strip()
        if re.fullmatch(r'= [^=].* =', line):
            if article is not None:
                yield article.hexdigest()
            article = hashlib.sha256()
        if line and article is not None:
            article.update(line.encode() + b'\n')
    if article is not None:
        yield article.hexdigest()


def verify(data, sealed):
    original = file_hash(data / 'data.json')
    require(original == 'f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1',
            'unrecognized XIII')
    meta = json.loads((data / 'data.json').read_bytes())
    m = json.loads((sealed / 'manifest.json').read_bytes())
    require(m['data_sha256'] == original and m['seed'] == meta['seed'], 'lineage')
    source = m['source']
    require(source in ('train.parquet', 'wiki.train.raw'), 'source')
    splits = ['train', 'dev', 'test']
    for name in [source, 'tokenizer.json'] + [s + e for s in splits for e in ('.bin', '.idx')]:
        require(file_hash(data / name) == meta['files'][name] == m['verified'][name], name)
    for name in ['sealed.bin', 'sealed.idx']:
        require(file_hash(sealed / name) == m['files'][name], name)
    vocab = byte_vocab(data / 'tokenizer.json')
    old = {}
    for split in splits:
        docs = list(documents(data, split, vocab))
        require(len(docs) == meta['splits'][split]['docs'] == m['excluded'][split]['docs'], split)
        require(sum(d['n_tokens'] + 1 for d in docs) == meta['splits'][split]['tokens']
                == m['excluded'][split]['tokens'], split + ' tokens')
        old[split] = docs
    keys = ['normalized', 'body', 'bpe', 'sha256', 'title']
    excluded = {k: {doc[k] for docs in old.values() for doc in docs} for k in keys}
    require(len(m['excluded_set_sha256']) in (3, 4), 'manifest version')
    require([digest(''.join(sorted(excluded[k])).encode()) for k in ['normalized','body','bpe','title'][:len(m['excluded_set_sha256'])]]
            == m['excluded_set_sha256'], 'excluded fingerprints')
    order = list(source_hashes(data / source))
    require(len(order) == m['source_docs'], 'source count')
    indices = list(range(len(order)))
    random.Random(meta['seed']).shuffle(indices)
    ordered = [order[i] for i in indices]
    require(list(dict.fromkeys(ordered))[:len(old['train'])] ==
            [doc['sha256'] for doc in old['train']], 'XIII train order')
    new = list(documents(sealed, 'sealed', vocab))
    require(len(new) == len(m['docs']) == 128, 'XIV count')
    lengths = [d['n_tokens'] for d in new]
    require(sum(lengths) == m['n_tokens'], 'XIV tokens')
    ranks = []
    for j, (doc, row) in enumerate(zip(new, m['docs'])):
        rank = row['rank']
        ranks.append(rank)
        require(row['id'] == j and all(doc[k] == row[k] for k in doc if k != 'title' or len(m['excluded_set_sha256']) == 4), 'XIV digest')
        require(rank >= max(2048, len(old['train'])) and indices[rank] == row['index']
                and ordered[rank] == doc['sha256'], 'XIV order')
    require(ranks == sorted(set(ranks)), 'repeated source rank')
    counts = {}
    for k in keys:
        values = [doc[k] for doc in new]
        counts[k] = dict(within=len(values)-len(set(values)),
                         old=len(set(values) & excluded[k]))
    counts['bpe_fit'] = len(set(ordered[:2048]) & {doc['sha256'] for doc in new})
    return dict(manifest_sha256=file_hash(sealed / 'manifest.json'), overlap=counts,
                lengths=dict(min=min(lengths), max=max(lengths), sum=sum(lengths)),
                ranks=[min(ranks), max(ranks)], docs=len(new))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sealed', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.data, args.sealed)
    print(json.dumps(result, indent=2))
    for key, count in result['overlap'].items():
        require(not (any(count.values()) if isinstance(count, dict) else count), key)
