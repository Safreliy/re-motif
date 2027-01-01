"""Verified S19 inputs and A's paired byte windows."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import sys

INPUT = Path("data/s19").resolve()
INPUT_SHA = "555cac26426fc3ab55f6810ceb50e4afe0a9f57e14dad76b48a9a05867880ae8"


def digest(raw):
    return sha256(raw).hexdigest()


@lru_cache
def bind_inputs():
    manifest = (INPUT / "SHA256SUMS").read_bytes()
    if digest(manifest) != INPUT_SHA:
        raise ValueError("S19 input manifest SHA mismatch")
    expected = {}
    for line in manifest.decode("ascii").splitlines():
        fingerprint, name = line.split(None, 1)
        if not re.fullmatch(r"[a-zA-Z0-9_.]+", name) or name in expected:
            raise ValueError("Invalid S19 manifest entry")
        if digest((INPUT / name).read_bytes()) != fingerprint:
            raise ValueError(f"S19 input SHA mismatch for {name}")
        expected[name] = fingerprint
    sys.path.insert(0, str(INPUT))
    from importlib import import_module
    for name in ("model_s17", "runtime_s17", "codec_s17", "evolution_s17", "panel_s19",
                 "brown_fit_s18"):
        module = import_module(name)
        if Path(module.__file__).resolve() != INPUT / (name + ".py"):
            raise ValueError(f"S19 imported from an unpinned location: {name}")
    return expected


@dataclass
class Windows:
    values: object
    document_index: list
    documents: list
    fingerprints: set
    inventory: dict


def make_windows(rows, limit=None, exclude=()):
    import numpy as np
    from model_s17 import SEQ

    documents, document_index = [], []
    values = bytearray()
    seen = set()
    sequence = sha256()
    candidates = within = across = short = 0
    for key, group, raw in rows:
        starts = list(range(0, len(raw) - SEQ, SEQ))
        if not starts:
            short += 1
        if limit and len(starts) > limit:
            starts = [starts[i * (len(starts) - 1) // (limit - 1)] for i in range(limit)]
        for start in starts:
            candidates += 1
            window = raw[start:start + SEQ + 1]
            fingerprint = sha256(window).digest()
            if fingerprint in exclude:
                across += 1
                continue
            if fingerprint in seen:
                within += 1
                continue
            seen.add(fingerprint)
            sequence.update(fingerprint)
            values.extend(window)
            document_index.append(len(documents))
        if len(document_index) and document_index[-1] == len(documents):
            documents.append((digest(key.encode()), digest(group.encode())))
    windows = np.frombuffer(values, dtype=np.uint8).reshape(-1, SEQ + 1)
    return Windows(windows, document_index, documents, seen, {
        "ordered_window_hashes_sha256": sequence.hexdigest(),
        "candidates": candidates, "windows": len(windows), "short_documents": short,
        "within_split_exact_duplicates_excluded": within,
        "cross_split_exact_duplicates_excluded": across, "scored_documents": len(documents),
    })


def training_windows():
    from panel_s19 import load

    train_rows, dev_rows = load("wt", "train"), load("wt", "dev")
    if ({key for key, _, _ in train_rows} & {key for key, _, _ in dev_rows}
            or {group for _, group, _ in train_rows} & {group for _, group, _ in dev_rows}):
        raise ValueError("S19 WT train/dev overlap by document or group")
    # Reserve the full dev grid before deduplicating train, even windows unscored on dev.
    reserved = make_windows(dev_rows)
    dev = make_windows(dev_rows, limit=12)
    train = make_windows(train_rows, exclude=reserved.fingerprints)
    if train.fingerprints & dev.fingerprints:
        raise ValueError("S19 WT train/dev overlap by full window")
    return train, dev, reserved
