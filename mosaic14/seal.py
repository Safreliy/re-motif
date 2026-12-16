"""Build a new held-out split without rewriting any XIII files."""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from data import articles, sha

XIII = "f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1"


def key(s):
    normalized = " ".join(unicodedata.normalize("NFKC", s).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def seal(data, out, count=128, expected=XIII):
    from local_bpe import LocalBPE

    if sha(data/"data.json") != expected:
        raise ValueError("wrong source manifest")
    meta = json.loads((data/"data.json").read_text())
    source = "train.parquet" if "train.parquet" in meta["files"] else "wiki.train.raw"
    names = [source, "tokenizer.json"] + [s+e for s in ("train","dev","test") for e in (".bin",".idx")]
    for name in names:
        if sha(data/name) != meta["files"][name]:
            raise ValueError(name)
    tok = LocalBPE(data/"tokenizer.json")
    seen = [set(), set(), set(), set()]
    proof = {}
    def hashes(s, raw):
        return key(s), key(s.partition("\n")[2]), hashlib.sha256(raw).hexdigest(), key(s.partition("\n")[0])

    for split in ("train","dev","test"):
        idx = np.fromfile(data/(split+".idx"), "<i8")
        ids = np.memmap(data/(split+".bin"), "<u2", "r")
        if idx[0] or idx[-1] != len(ids) or len(idx)-1 != meta["splits"][split]["docs"]:
            raise ValueError(split)
        for a,z in zip(idx, idx[1:]):
            if ids[a] or z-a < 2:
                raise ValueError((split,int(a)))
            x = ids[a+1:z]
            s = tok.decode(x.tolist())
            if a < 300000 and tok.encode(s) != x.tolist():
                raise ValueError(("BPE mismatch",split,int(a)))
            for bank,h in zip(seen,hashes(s,x.tobytes())):
                bank.add(h)
        proof[split] = dict(docs=len(idx)-1,tokens=len(ids))
        print(split, proof[split], flush=True)
    fingerprints = [hashlib.sha256("".join(sorted(bank)).encode()).hexdigest() for bank in seen]
    train = list(articles(data/source))
    order = list(range(len(train)))
    random.Random(meta["seed"]).shuffle(order)
    docs, blocks, offsets, skipped = [], [], [0], Counter()
    for rank,i in enumerate(order):
        s = train[i]
        if key(s) in seen[0]:
            skipped["normalized"] += 1
            continue
        if rank < max(2048,proof["train"]["docs"]):
            raise ValueError("source/tokenizer order mismatch")
        x = tok.encode(s)
        if tok.decode(x) != s:
            raise ValueError("nonlossless BPE")
        raw = np.asarray(x,"<u2").tobytes()
        hs = hashes(s,raw)
        if hs[1] in seen[1] or hs[2] in seen[2]:
            skipped["body_or_bpe"] += 1
            continue
        if hs[3] in seen[3]:
            skipped["title"] += 1
            continue
        for bank,h in zip(seen,hs):
            bank.add(h)
        blocks.append(b"\0\0"+raw)
        offsets.append(offsets[-1]+1+len(x))
        docs.append(dict(id=len(docs),rank=rank,index=i,n_tokens=len(x),normalized=hs[0],
                         body=hs[1],bpe=hs[2],title=hs[3],sha256=hashlib.sha256(s.encode()).hexdigest()))
        if len(docs)==count:
            break
    if len(docs)!=count:
        raise ValueError("insufficient unused documents")
    out.mkdir(parents=True,exist_ok=False)
    (out/"sealed.bin").write_bytes(b"".join(blocks))
    np.asarray(offsets,"<i8").tofile(out/"sealed.idx")
    manifest = dict(version=2,data_sha256=expected,source=source,source_docs=len(order),seed=meta["seed"],
                    verified={n:meta["files"][n] for n in names},excluded=proof,excluded_set_sha256=fingerprints,
                    skipped=dict(skipped),docs=docs,n_tokens=offsets[-1]-count,
                    files={n:sha(out/n) for n in ("sealed.bin","sealed.idx")})
    path = out/"manifest.json"
    path.write_bytes(json.dumps(manifest,indent=2).encode())
    print(sha(path),manifest["n_tokens"],skipped)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    seal(args.data,args.out)
