"""Lossless D11 mask coding. XOR the bitsets and FP16 biases before DEFLATE."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import torch


def canonical(mask):
    """Version 1 is BGE-M3, width 4096 and bias 1024, no fitted factors."""
    if set(mask) != {"revision", "rows", "map_sha256"} or len(mask["rows"]) != 24:
        raise ValueError("Need a 24-layer bitset-plus-bias recipe")
    payload = bytearray()
    for expected, (i, n, keep, bias) in enumerate(mask["rows"]):
        if (i != expected or n != 4096 or keep.shape != (512,) or keep.dtype != torch.uint8
                or bias.shape != (1024,) or bias.dtype != torch.float16):
            raise ValueError("Mask dimensions or dtypes differ")
        payload.extend(keep.numpy().tobytes())
        payload.extend(bias.numpy().astype("<f2", copy=False).tobytes())
    return bytes(payload)


def xor(a, b):
    if len(a) != len(b):
        raise ValueError("Mask payload size mismatch")
    return bytes(x^y for x,y in zip(a,b))


def pack(target, parent=None):
    raw = canonical(target)
    if parent is not None:
        if parent["revision"] != target["revision"]:
            raise ValueError("Revision mismatch")
        reference = canonical(parent)
        magic, baseline, payload = b"M8D1", hashlib.sha256(reference).digest(), xor(raw, reference)
    else:
        magic, baseline, payload = b"M8Z1", b"", raw
    adapter = bytes.fromhex(target["map_sha256"]) if target["map_sha256"] else bytes(32)
    return (magic + bytes.fromhex(target["revision"]) + adapter + hashlib.sha256(raw).digest()
            + baseline + zlib.compress(payload, 9))


def unpack(data, parent=None):
    if data[:4] not in (b"M8D1", b"M8Z1"):
        raise ValueError("Unknown mask codec")
    revision = data[4:24].hex()
    adapter = data[24:56].hex() if any(data[24:56]) else None
    delta = data[:4] == b"M8D1"
    payload = zlib.decompress(data[120 if delta else 88:])
    if delta:
        if parent is None or parent["revision"] != revision:
            raise ValueError("Matching shared recipe required")
        reference = canonical(parent)
        if hashlib.sha256(reference).digest() != data[88:120]:
            raise ValueError("Wrong shared mask")
        payload = xor(reference, payload)
    if len(payload) != 61440 or hashlib.sha256(payload).digest() != data[56:88]:
        raise ValueError("Corrupt mask")
    rows = []
    for i in range(24):
        keep = np.frombuffer(payload, dtype=np.uint8, offset=i*2560, count=512).copy()
        bias = np.frombuffer(payload, dtype="<f2", offset=i*2560+512, count=1024).copy()
        rows.append((i, 4096, torch.from_numpy(keep), torch.from_numpy(bias)))
    return dict(rows=rows, revision=revision, map_sha256=adapter)


def read_mask(path, base_path=None):
    if Path(path).suffix in (".m8d", ".m8z"):
        return unpack(Path(path).read_bytes(), read_mask(base_path) if base_path else None)
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shared", required=True, type=Path)
    p.add_argument("--target", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    base, target = read_mask(args.shared), read_mask(args.target)
    encoded = pack(target, base)
    args.out.write_bytes(encoded)
    restored = read_mask(args.out, args.shared)
    if canonical(restored) != canonical(target) or restored["map_sha256"] != target["map_sha256"]:
        raise ValueError("Roundtrip failure")
    changes = sum(int(np.unpackbits((a[2]^b[2]).numpy()).sum()) for a,b in zip(base["rows"], target["rows"]))
    print(json.dumps(dict(target=str(args.target), shared=str(args.shared),
                          target_pt_bytes=args.target.stat().st_size,
                          compressed_full_bytes=len(pack(target)), delta_bytes=len(encoded),
                          delta_sha256=hashlib.sha256(encoded).hexdigest(), changed_bits=changes)))


if __name__ == "__main__":
    main()
