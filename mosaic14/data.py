"""Prepare WikiText raw parquet splits or extracted UTF-8 wiki.*.raw."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lines(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
            yield from batch.column(0).to_pylist()
    else:
        with path.open(encoding="utf8") as f:
            yield from f


def articles(path):
    buf = []
    for row in lines(path):
        line = row.strip()
        if re.fullmatch(r"= [^=].* =", line):
            if buf:
                yield "".join(buf)
            buf = [line + "\n"]
        elif buf and line:
            buf.append(line + "\n")
    if buf:
        yield "".join(buf)


def prepare(root, vocab, limit, seed):
    paths = {}
    for split in ("train", "dev", "test"):
        path = root / (split + ".parquet")
        if not path.exists():
            path = root / ("wiki." + ("valid" if split == "dev" else split) + ".raw")
        paths[split] = path
    meta = dict(vocab=vocab, seed=seed, limit=limit, eos=0, files={}, splits={})
    train = list(articles(paths["train"]))
    random.Random(seed).shuffle(train)
    if vocab == 257:
        def encode(texts):
            return [np.frombuffer(t.encode(), dtype="u1").astype("<u2")+1 for t in texts]
    else:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.train_from_iterator(train[:2048], trainers.BpeTrainer(
            vocab_size=vocab, special_tokens=["<|doc|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
        assert tok.get_vocab_size() == vocab
        tok.save(str(root / "tokenizer.json"))
        meta["files"]["tokenizer.json"] = sha(root / "tokenizer.json")

        def encode(texts):
            return [e.ids for e in tok.encode_batch(texts)]
    seen = set()
    for split, path in paths.items():
        docs = train if split == "train" else list(articles(path))
        offsets = [0]
        binary = root / (split + ".bin")
        index = root / (split + ".idx")
        with binary.open("wb") as f:
            for i in range(0, len(docs), 64):
                for t, ids in zip(docs[i:i+64], encode(docs[i:i+64])):
                    digest = hashlib.sha256(t.encode()).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    f.write(b"\0\0")
                    f.write(np.asarray(ids, dtype="<u2").tobytes())
                    offsets.append(offsets[-1]+1+len(ids))
                if split == "train" and limit and offsets[-1] >= limit:
                    break
        if len(offsets) < 2:
            raise ValueError(f"No documents in {path}")
        np.asarray(offsets, dtype="<i8").tofile(index)
        for p in (path, binary, index):
            meta["files"][p.name] = sha(p)
        meta["splits"][split] = dict(docs=len(offsets)-1, tokens=offsets[-1])
        print(split, meta["splits"][split], flush=True)
    (root / "data.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=130013)
    args = parser.parse_args()
    prepare(args.data, args.vocab, args.limit, args.seed)
