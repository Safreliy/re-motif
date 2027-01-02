"""No eval input at fit. Hash every shard before parsing. Never log tokens."""

from collections import Counter
import gzip
import hashlib
import json
import numpy as np
from patch import require

INDEX = "b1f107dd5041ade0142ee4e239d160485ac8e2e72f28656d4090d730df439100"
SUMS = "91ff8dc1a965bc98e3e6d8d81335142b64e8e47427bf3b435df1272849be6d3c"
WT = "b5eced0a9bb22b409ea573028aa0909d73d05c0b0177e710bbe317416481c885"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
DOMAINS = ("pg_ops", "pg_sql", "brown")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    require(sha(raw) == pin, path.name)
    return raw


def domain(root, name, split, tokenizer, *, locked=False):
    require(name in DOMAINS and split in ("train", "dev", "eval"), "split")
    require(split != "eval" or locked, "holdout")
    key = f"{name}.{split}.jsonl.gz"
    files = json.loads(checked(root / "index.json", INDEX))["files"]
    sums = checked(root / "SHA256SUMS", SUMS).decode().splitlines()
    spec = files[key]
    require(spec["sha256"] + "  " + key in sums, "sums")
    raw = gzip.decompress(checked(root / key, spec["sha256"]))
    require(sha(raw) == spec["decoded_sha256"], "decoded")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == len({r["id"] for r in rows}) == spec["documents"], "documents")
    require(sorted({r["group"] for r in rows}) == sorted(spec["groups"]), "groups")
    return [
        (
            r["group"],
            r["id"],
            np.asarray(
                tokenizer.encode(r["text"], add_special_tokens=False).ids, dtype="<i4"
            ),
        )
        for r in rows
    ]


def wt(root, split, *, locked=False):
    require(split in ("fit", "dev") or locked and split == "eval", "holdout")
    spec = json.loads(checked(root / "index.json", WT))["split"][split]
    off = json.loads(checked(root / f"{split}.offsets.json", spec["offsets_sha256"]))
    data = np.frombuffer(checked(root / f"{split}.i32", spec["data_sha256"]), "<i4")
    return [(str(i), i, data[l:r]) for i, (l, r) in enumerate(zip(off, off[1:]))]


def tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_str(checked(path, TOKENIZER).decode())


def separate(a, b):
    for i in (0, 1):
        require(not {r[i] for r in a}.intersection(r[i] for r in b), "split overlap")


def grams(x):
    x = x.astype(np.uint64)
    out = np.zeros(max(0, len(x) - 15), np.uint64)
    for i in range(16):
        out *= 1000003
        out += x[i : i + len(out)]
    return out


def windows(rows):
    for group, _, ids in rows:
        for i in range(0, len(ids) - 128, 128):
            yield group, ids[i : i + 129]


def reference(rows):
    hashes = np.concatenate([grams(x) for _, _, x in rows])
    hashes.sort()
    return hashes, {sha(x.tobytes()) for _, x in windows(rows)}


def filtered(rows, ref, *, all_groups=True):
    hashes, exact = ref
    audit = {g: Counter() for g, _, _ in rows}
    seen = set()
    selected = []
    for g, x in windows(rows):
        c = audit[g]
        c["total"] += 1
        digest = sha(x.tobytes())
        h = grams(x)
        if digest in exact:
            c["exact"] += 1
        if np.any(hashes[np.minimum(np.searchsorted(hashes, h), len(hashes) - 1)] == h):
            c["excluded16"] += 1
            continue
        if digest in seen:
            c["duplicate"] += 1
            continue
        seen.add(digest)
        c["kept"] += 1
        selected.append((g, x))
    require(not all_groups or all(c["kept"] for c in audit.values()), "lost group")
    return selected, audit


def training(rows, top, seed, name, steps, batch, encode):
    sequences = [encode(x, top) for _, _, x in rows]
    pool = np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(z, 129)[::128]
            for z in sequences
            if len(z) >= 129
        ]
    )
    rng = np.random.default_rng([12, seed, DOMAINS.index(name)])
    n = steps * batch
    indices = np.concatenate(
        [rng.permutation(len(pool)) for _ in range((n + len(pool) - 1) // len(pool))]
    )[:n]
    data = pool[indices].reshape(steps, batch, 129)
    return data, dict(
        pool_sha=sha(pool.tobytes()),
        pool_windows=len(pool),
        order_sha=sha(indices.astype("<i8").tobytes()),
        batch_sha=sha(data.tobytes()),
        unique_windows=len(np.unique(indices)),
        raw_starts=int((data[:, :, 1:] <= 447).sum()),
        targets=n * 128,
    )
