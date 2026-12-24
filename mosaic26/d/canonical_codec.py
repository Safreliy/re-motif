"""Verify the complete decoded parameter archive identity independent of ZIP layout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

from .weights import sha

SCHEMA = "mosaic26-olala-canonical-codec-v1"


def encoded(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()


def canonical(value, counts):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise ValueError(f"Unsupported tensor layout {value.layout}")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest = hashlib.sha256(memoryview(raw)).hexdigest()
        counts[0] += 1
        counts[1] += value.nbytes
        return ["tensor", str(value.dtype), list(value.shape), digest]
    if isinstance(value, dict):
        items = []
        for key, field in value.items():
            if type(key) not in (str, int):
                raise TypeError(f"Unsupported dictionary key type {type(key).__name__}")
            items.append(([type(key).__name__, key], canonical(field, counts)))
        return ["dict", sorted(items, key=lambda item: encoded(item[0]))]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [canonical(field, counts) for field in value]]
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite codec metadata")
        return ["float", value.hex()]
    if value is None or type(value) in (bool, int, str):
        return [type(value).__name__, value]
    raise TypeError(f"Unsupported codec metadata type {type(value).__name__}")


def payload_hash(path):
    if sys.byteorder != "little":
        raise ValueError("Olala archive canonical hashing requires little-endian CPU byte order")
    payload = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    counts = [0, 0]
    fields = canonical(payload, counts)
    return {"canonical_sha256": hashlib.sha256(encoded([SCHEMA, fields])).hexdigest(),
            "tensors": counts[0], "tensor_bytes": counts[1]}


def verify(args):
    manifest = json.loads(args.manifest.read_bytes())
    if (manifest["schema"] != SCHEMA or len(manifest["patches"]) != 21
            or len({row["windows_sha256"] for row in manifest["patches"]}) != 21
            or len({row["filename"] for row in manifest["patches"]}) != 21):
        raise ValueError("Expected 21 distinct frozen native Olala weights")
    results = {}
    ranges = None
    for row in manifest["patches"]:
        name = row["filename"]
        if args.side == "windows":
            path = Path(row["windows_path"])
            physical = sha(path)
            if physical != row["windows_sha256"]:
                raise ValueError(f"Windows source weight differs from the frozen SHA: {name}")
        else:
            path = args.root / name
            receipt_path = args.root / f"{name}.restore.json"
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_bytes())
            else:
                if not args.recipes or not args.ranges:
                    raise FileNotFoundError(f"No local reconstruction receipt for {name}")
                from .wire import restore_package
                from .weights import Ranges

                source = args.recipes / name
                if sha(source) != row["recipe_sha256"]:
                    raise ValueError(f"Wire recipe SHA differs: {name}")
                args.root.mkdir(parents=True, exist_ok=True)
                if ranges is None:
                    ranges = Ranges(args.ranges)
                receipt = restore_package(source, path, ranges, torch.device("cpu"))
                with receipt_path.open("x", encoding="utf-8") as file:
                    json.dump(receipt, file, indent=2)
            physical = sha(path)
            if (receipt["artifact_sha256"] != physical or receipt["index_mismatches"]
                    or receipt["recipe_sha256"] != row["recipe_sha256"]
                    or receipt["source_file_sha256"] != row["source_file_sha256"]):
                raise ValueError(f"Wire reconstruction differs from its frozen receipt: {name}")
        results[name] = dict(windows_sha256=row["windows_sha256"], physical_sha256=physical,
                             physical_bytes=path.stat().st_size, recipe_sha256=row["recipe_sha256"],
                             **payload_hash(path))
        print(f"{name} {results[name]['canonical_sha256']}", flush=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dict(schema=SCHEMA, manifest_sha256=sha(args.manifest), side=args.side,
                       torch=torch.__version__, results=results), file, indent=2)
        file.write("\n")


def compare(args):
    windows = json.loads(args.windows.read_bytes())
    local = json.loads(args.local.read_bytes())
    if (windows["schema"] != SCHEMA or local["schema"] != SCHEMA or windows["side"] != "windows"
            or local["side"] != "reconstructed" or windows["manifest_sha256"] != local["manifest_sha256"]
            or windows["results"].keys() != local["results"].keys() or len(windows["results"]) != 21):
        raise ValueError("Canonical verification receipts do not cover the same 21 weights")
    outcomes = {}
    for name, current in windows["results"].items():
        other = local["results"][name]
        if current["physical_sha256"] != current["windows_sha256"]:
            raise ValueError(f"Windows receipt did not verify the frozen archive: {name}")
        for key in ("windows_sha256", "recipe_sha256", "canonical_sha256", "tensors", "tensor_bytes"):
            if current[key] != other[key]:
                raise ValueError(f"Canonical reconstruction differs on {name}: {key}")
        outcomes[name] = {"windows_sha256": current["physical_sha256"],
                          "local_container_sha256": other["physical_sha256"],
                          "canonical_sha256": current["canonical_sha256"]}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(dict(schema=SCHEMA, manifest_sha256=windows["manifest_sha256"],
                       windows_receipt_sha256=sha(args.windows), local_receipt_sha256=sha(args.local),
                       outcomes=outcomes), file, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("verify")
    one.add_argument("manifest", type=Path)
    one.add_argument("output", type=Path)
    one.add_argument("--side", required=True, choices=("windows", "reconstructed"))
    one.add_argument("--root", type=Path)
    one.add_argument("--recipes", type=Path)
    one.add_argument("--ranges", type=Path)
    two = commands.add_parser("compare")
    two.add_argument("windows", type=Path)
    two.add_argument("local", type=Path)
    two.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "verify" and args.side == "reconstructed" and not args.root:
        parser.error("Local verification requires a dedicated --root directory")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    (verify if args.command == "verify" else compare)(args)


if __name__ == "__main__":
    main()
