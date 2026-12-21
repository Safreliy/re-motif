"""Audit the pinned Qwen4 MTP index and SafeTensors headers without loading weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
ROOT = f"https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/{REVISION}/"
INDEX_SHA = "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"
CONFIG_SHA = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f"
RUNTIME_SHA = "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce"
MAX_HEADER = 16 * 1024**2


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return raw


def ranged(shard, begin, end):
    size = end - begin + 1
    request = Request(ROOT + shard, headers={"Range": f"bytes={begin}-{end}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=30) as reply:
        header = reply.headers.get("Content-Range", "")
        if reply.status != 206 or not re.fullmatch(rf"bytes {begin}-{end}/[0-9]+", header):
            raise ValueError(f"Remote server did not honor the bounded range for {shard}")
        raw = reply.read(size + 1)
    if len(raw) != size:
        raise ValueError(f"Unexpected range size for {shard}")
    return raw


def header(shard, local):
    if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
        raise ValueError("Invalid SafeTensors shard name")
    if local is None:
        size = struct.unpack("<Q", ranged(shard, 0, 7))[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("Unreasonable header length")
        return ranged(shard, 8, 7 + size)
    with (local / shard).open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < size <= MAX_HEADER:
            raise ValueError("Unreasonable header length")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("Truncated header")
        return raw


def evidence(index_path, config_path, runtime_path, local):
    mapping = json.loads(checked(index_path, INDEX_SHA))["weight_map"]
    config = json.loads(checked(config_path, CONFIG_SHA))["text_config"]
    runtime = checked(runtime_path, RUNTIME_SHA).decode("utf-8")
    keys = {key: file for key, file in mapping.items() if key.startswith("mtp.")}
    counts = Counter(keys.values())
    raw_bytes, tensor_counts, reports = Counter(), Counter(), {}
    scales = 0
    for shard, expected in sorted(counts.items()):
        raw = header(shard, local)
        mtp = {key: entry for key, entry in json.loads(raw).items() if key.startswith("mtp.")}
        if set(mtp) != {key for key, owner in keys.items() if owner == shard} or len(mtp) != expected:
            raise ValueError("Index and shard disagree on MTP membership")
        for key, record in mtp.items():
            first, last = record["data_offsets"]
            if last <= first:
                raise ValueError("Invalid tensor byte range")
            raw_bytes[record["dtype"]] += last - first
            tensor_counts[record["dtype"]] += 1
            if key.endswith("_scale_inv"):
                scales += last - first
        reports[shard] = {"header_sha256": sha(raw), "header_bytes": len(raw), "tensors": expected}
    raw_total = sum(raw_bytes.values())
    float8_bytes = sum(count for dtype, count in raw_bytes.items() if dtype.startswith("F8_"))
    occurrences = [number for number, line in enumerate(runtime.splitlines(), 1) if "mtp" in line.lower()]
    if not occurrences or any("_keys_to_ignore_on_load_unexpected" not in runtime.splitlines()[i - 1]
                              for i in occurrences):
        raise ValueError("Expected only the verified ignore declarations in the installed MTP runtime audit")
    return {
        "source_revision": REVISION, "config_sha256": CONFIG_SHA, "index_sha256": INDEX_SHA,
        "runtime_sha256": RUNTIME_SHA, "runtime_mtp_only_ignore_lines": occurrences,
        "keys": len(keys), "tensor_counts_by_dtype": dict(tensor_counts),
        "raw_bytes_by_dtype": dict(raw_bytes), "scale_bytes": scales,
        "raw_total_bytes": raw_total,
        "minimum_expanded_bf16_bytes_with_existing_non_fp8_dtype": raw_total + float8_bytes - scales,
        "mtp_config": config["mtp"], "dedicated_embeddings": config["mtp_use_dedicated_embeddings"],
        "vocab": config["vocab_size"], "hidden": config["hidden_size"], "shards": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path)
    source.add_argument("--public-headers", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evidence(args.index, args.config, args.runtime, args.model_dir),
                     indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
