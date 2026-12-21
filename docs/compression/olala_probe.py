"""Verify Olala expert storage and optionally fetch one BF16 pair without loading the model."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

REVISION = "8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7"
URL = f"https://huggingface.co/OVHaiLLM/Olala-v1.0-mini-7A1B/resolve/{REVISION}/model.safetensors"
SIZE = 13_579_677_592
HEADER = 103_288
HEADER_SHA = "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"


def fetch(offset, count):
    end = offset + count - 1
    request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{end}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        expected = f"bytes {offset}-{end}/{SIZE}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Unexpected HTTP range, refusing to download the whole model")
        data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Truncated or oversized range")
        return data


def inspect_header(raw):
    if hashlib.sha256(raw).hexdigest() != HEADER_SHA or int.from_bytes(raw[:8], "little") != HEADER - 8:
        raise ValueError("Checkpoint header mismatch")
    tensors = json.loads(raw[8:])
    pairs = []
    for layer in range(36):
        prefix = f"model.layers.{layer}.mlp.experts."
        pair = {}
        for key, name, rows, cols in (("up", "experts", 768, 384), ("down", "output_experts", 384, 768)):
            tensor = tensors[prefix + name + ".weight"]
            start, end = tensor["data_offsets"]
            stride = 2 * rows * cols
            if (tensor["shape"] != [256, rows, cols] or tensor["dtype"] != "BF16"
                    or end - start != stride * 256 or not 0 <= start < end <= SIZE - HEADER):
                raise ValueError(f"Unexpected expert layout in layer {layer}")
            pair[key] = (HEADER + start, stride, [rows, cols])
        pairs.append(pair)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, default=0, choices=range(36), metavar="0..35")
    parser.add_argument("--expert", type=int, default=0, choices=range(256), metavar="0..255")
    parser.add_argument("--out", type=Path, help="New directory for two raw little-endian BF16 matrices")
    args = parser.parse_args()
    pairs = inspect_header(fetch(0, HEADER))
    routed = sum(stride * 256 for pair in pairs for _, stride, _ in pair.values())
    report = dict(revision=REVISION, file_bytes=SIZE, routed_bytes=routed,
                  file_ratio_if_routed_halved=SIZE / (SIZE - routed // 2))
    if args.out:
        if args.out.exists():
            parser.error("Output must be a new directory")
        report.update(layer=args.layer, expert=args.expert, matrices={})
        with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
            dest = Path(temp) / "pair"
            dest.mkdir()
            for key, (base, stride, shape) in pairs[args.layer].items():
                start = base + stride * args.expert
                block = fetch(start, stride)
                (dest / (key + ".bf16")).write_bytes(block)
                report["matrices"][key] = dict(offset=start, shape=shape, sha256=hashlib.sha256(block).hexdigest())
            (dest / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            dest.rename(args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
