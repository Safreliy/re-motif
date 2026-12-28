"""Rebuild public inputs into a separate cache, never read benchmark test splits."""
import argparse
import hashlib
from pathlib import Path
import re
import unicodedata

WIKI = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/'
SMOL = 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/'
QWEN = 'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check(path, digest):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != digest:
            raise ValueError('unexpected digest for '+path.name)


def get(d, url, digest):
    import requests
    target = d/url.rsplit('/',1)[1]
    if not target.exists():
        tmp = target.with_suffix(target.suffix+'.part')
        with requests.get(url, stream=True, timeout=(20,120)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for block in r.iter_content(2**20):
                    f.write(block)
        check(tmp,digest)
        tmp.rename(target)
    check(target,digest)
    return target


def corpus(src):
    import pyarrow.parquet as pq
    lines = []
    for batch in pq.ParquetFile(src).iter_batches(batch_size=8192, columns=['text'], use_threads=False):
        for line in batch.column(0).to_pylist():
            text = line.strip()
            if (re.fullmatch(r'=\s*[^=].*?\s*=',text)
                    and not text[1:].lstrip().startswith('=') and not text[:-1].rstrip().endswith('=')):
                if lines:
                    yield lines[0], ''.join(lines[1:]).strip()
                lines = [line]
            elif lines:
                lines.append(line)


def prepare_smol(d):
    import numpy as np
    from tokenizers import Tokenizer
    from smollm.q5_common import _MODEL, _CONFIG, FIT_FILES
    get(d, SMOL+'model.safetensors', _MODEL)
    get(d, SMOL+'config.json', _CONFIG)
    tok = get(d, SMOL+'tokenizer.json',
              '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c')
    src = get(d, WIKI+'wikitext-103-raw-v1/train-00000-of-00002.parquet',
              '74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212')
    # Follow the historical Q5 sampling order but stop after its open fit prefix.
    groups, seen = [[],[],[]], set()
    for title, body in corpus(src):
        if len(body)<2200:
            continue
        keys = [sha(' '.join(unicodedata.normalize('NFKC',s).casefold().split()).encode())
                for s in (title,body,body[:700],body[-700:])]
        if seen.intersection(keys):
            continue
        seen.update(keys)
        uid = sha(('q2-wt103-v1|'+keys[1]).encode())
        bucket = int(uid[:8],16)%10
        groups[0 if bucket<5 else 1 if bucket<7 else 2].append((uid,keys[1],body[:6000]))
    fresh = [r for group,n in zip(groups,(1024,384,768)) for r in sorted(group)[n:]]
    enc = Tokenizer.from_file(str(tok))
    rows, seen = [], set()
    for _,key,body in sorted(fresh,key=lambda r:sha(('mosaic-q5-v1|'+r[1]).encode())):
        ids = enc.encode(body,add_special_tokens=False).ids[:513]
        prefixes = {tuple(ids[:128]),tuple(ids[-128:])}
        if len(ids)!=513 or seen.intersection(prefixes):
            continue
        seen.update(prefixes)
        rows.append((sha(('mosaic-q5-v1|'+key).encode()),ids))
        if len(rows)==2048:
            break
    for name, data in [('fit.ids', ''.join(k+'\n' for k,_ in rows).encode()),
                       ('smol-fit.i32',np.array([ids for _,ids in rows],dtype='<i4').tobytes())]:
        if sha(data) != FIT_FILES[name]:
            raise ValueError('did not reproduce the original SmolLM2 split')
        if not (d/name).exists():
            (d/name).write_bytes(data)
        check(d/name,FIT_FILES[name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model',choices=('smollm','qwen'))
    parser.add_argument('directory',type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    if args.model=='smollm':
        prepare_smol(args.directory)
    else:
        from qwen.capture import FILES
        for name,digest in FILES.items():
            root = WIKI+'wikitext-2-raw-v1/' if name.endswith('.parquet') else QWEN
            get(args.directory,root+name,digest)
    print('Verified inputs for',args.model)


if __name__=='__main__':
    main()
