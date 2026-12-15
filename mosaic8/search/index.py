"""Verify that the ordered corpus is the one encoded in a runtime cache."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(rows):
    h = sha256()
    for row in rows:
        h.update(json.dumps([row["id"],row["text"]],ensure_ascii=False).encode())
    return h.hexdigest()


def load_index(folder, docs):
    folder = Path(folder)
    path = folder / "docs.npy"
    info = json.loads((folder / "docs.json").read_text(encoding="utf8"))
    expected = dict(count=len(docs), limit=256, sha_text=text_hash(docs))
    if info["config"] != expected or sha(path) != info["sha256"]:
        raise ValueError(f"index metadata mismatch in {folder}")
    if len(set(d["id"] for d in docs)) != len(docs):
        raise ValueError("duplicate passage IDs")
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(docs),1024) or matrix.dtype != np.float32:
        raise ValueError(f"unexpected index format {matrix.shape}, {matrix.dtype}")
    return matrix,info


def mapped_folder(cache, domain, path, rebuilt_root=None):
    root = Path(cache)/"reindex" if rebuilt_root is None else Path(rebuilt_root)
    return root/domain/sha(path)
