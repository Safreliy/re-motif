"""Portable S17 runtime for S18. The historical S17 workspace is unused."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
from time import time
from uuid import UUID

import numpy as np
import torch

from brown_fit_s18 import fit_documents
from model_s17 import SEQ

ASUS = Path("data").resolve()
HERE = Path(__file__).resolve().parent
S8_SLOT = ASUS / "s8-261229"
S8_PIN = "2665e02d67d68d8719a3790ad5bd78f073b899209e924ec4e51e5b275c2caa4d"
MAX_RSS_KIB = 4 * 1024**2
MAX_SCRATCH_BYTES = 2 * 1024**3
STARTS = tuple(range(0, 384, SEQ))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifest(directory, expected):
    actual = sha(directory / "SHA256SUMS")
    if actual != expected:
        raise ValueError(f"Manifest SHA mismatch: {directory.name}")
    checked = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=directory,
                             text=True, check=True, capture_output=True)
    return {"sha256": actual, "files": checked.stdout.splitlines()}


def require_slot():
    run_id = UUID(os.environ["ORCH_RUN_ID"])
    scratch = Path("/tmp") / f"s8-{run_id}"
    if (os.environ.get("S8_SCRATCH") != str(scratch)
            or os.environ.get("OMP_NUM_THREADS") != "2"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or not scratch.is_dir() or scratch.is_symlink()
            or scratch.stat().st_uid != os.geteuid()):
        raise RuntimeError("S18 requires this run's standard s8_slot.py CPU admission")
    return scratch


def guard(extra=0):
    scratch = require_slot()
    used = sum(path.stat().st_size for path in scratch.rglob("*")
               if path.is_file() and not path.is_symlink())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss >= MAX_RSS_KIB or used + extra > MAX_SCRATCH_BYTES:
        raise RuntimeError(f"S18 resource limit: {rss} KiB RSS, {used}+{extra} B scratch")
    return {"peak_rss_kib": rss, "scratch_bytes": used, "threads": torch.get_num_threads()}


def deadline():
    limit = os.environ.get("MOSAIC_S18_DEADLINE_UTC")
    if limit:
        cutoff = datetime.fromisoformat(limit)
        if cutoff.utcoffset() is None:
            raise ValueError("MOSAIC_S18_DEADLINE_UTC needs an explicit UTC offset")
        if time() >= cutoff.timestamp():
            raise TimeoutError("S18 requested computation deadline reached")


def initialize():
    deadline()
    scratch = require_slot()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    guard()
    return scratch, {"cpu_slot": verify_manifest(S8_SLOT, S8_PIN)}


def fit_panel():
    documents, panel = fit_documents()
    ranking = sorted(range(len(documents)), key=lambda row: hashlib.sha256(
        ("S17-Brown-partition-v1|" + documents[row][0]).encode("ascii")).digest())
    partition = {"train": ranking[:72], "compatibility": ranking[72:84], "validation": ranking[84:]}
    arrays = np.stack([np.stack([np.frombuffer(text[start:start + SEQ + 1], np.uint8)
                                 for start in STARTS]) for _, text in documents])
    ids = [key for key, _ in documents]
    receipt = {**panel, "window_offsets_bytes": list(STARTS), "window_bytes": SEQ + 1,
               "partition_ids": {split: [ids[i] for i in rows] for split, rows in partition.items()}}
    return torch.from_numpy(arrays).long(), ids, partition, receipt


def batches(train, seed, batch_size):
    order = [(row, window) for row in train for window in range(len(STARTS))]
    if len(order) % batch_size:
        raise ValueError("Training order must have no partial batches")
    rng = np.random.default_rng(np.random.SeedSequence([17, seed]))
    while True:
        yield from rng.permutation(order).reshape(-1, batch_size, 2)


def xy(windows):
    return windows[..., :-1], windows[..., 1:]


def scratch_dir(parent, name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Scratch name must be a single nonempty component")
    path = parent / name
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.geteuid() or not path.is_dir():
        raise ValueError("Unsafe S18 scratch")
    return path


def scratch_path(path):
    path = Path(path)
    scratch = require_slot().resolve()
    if not path.parent.resolve().is_relative_to(scratch) or path.is_symlink():
        raise ValueError("Model packages must be in this run's scratch")
    return path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
