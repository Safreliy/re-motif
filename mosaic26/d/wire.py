"""Rebuild packed RVQ indices from sealed native weights and compact learned books."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from .codec import WIDTH, nearest, scalar, unpack_rows
from .weights import HEADER_SHA, Ranges, sha


def tensor_sha(value):
    tensor = value.detach().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def export_package(source, out):
    if out.exists():
        raise FileExistsError(out)
    payload = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    metadata = {}
    for key, matrix in payload["matrices"].items():
        metadata[key] = {}
        names = ["indices", "residual"]
        if "bits" in matrix and payload["mode"] != "q4-func":
            names.append("scale")
        for name in names:
            if name in matrix:
                metadata[key][name] = {"shape": list(matrix[name].shape),
                                       "sha256": tensor_sha(matrix.pop(name))}
    payload["wire"] = dict(native_header_sha256=HEADER_SHA, source_file_sha256=sha(source),
                           source_file_bytes=source.stat().st_size, indices=metadata)
    torch.save(payload, out)
    return {"recipe_sha256": sha(out), "recipe_bytes": out.stat().st_size, **payload["wire"]}


def rebuild_matrix(matrix, weight, books):
    if "bits" in matrix:
        fitted = scalar(weight, matrix["bits"], matrix["block"])
        indices = fitted["indices"].to(weight.device)
        matrix["indices"] = indices.cpu()
        matrix.setdefault("scale", fitted["scale"])
        if "residual_book" not in matrix:
            return
        base = unpack_rows(indices, matrix["bits"]).float() - (1 << (matrix["bits"] - 1))
        scale = matrix["scale"].to(weight.device).float().repeat_interleave(matrix["block"], dim=-1)
        width = matrix["residual_width"]
        residual = (weight.float() / scale - base).reshape(-1, width)
        second = nearest(residual, books[matrix["residual_book"]])
    else:
        scale = matrix["scale"].to(weight.device).float()
        values = (weight.float() / scale[:, None]).reshape(-1, WIDTH)
        a, b = [books[key] for key in matrix["books"]]
        first = nearest(values, a)
        second = nearest(values - a[first], b)
        matrix["indices"] = first.reshape(len(scale), -1).byte().cpu()
    kept = matrix["residual_present"].to(second.device)
    matrix["residual"] = second.reshape(len(kept), -1)[kept].byte().cpu()


def restore_package(recipe, output, ranges, device, allow_index_differences=False):
    started = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    payload = torch.load(recipe, weights_only=True, map_location="cpu", mmap=True)
    metadata = payload.pop("wire")
    if metadata["native_header_sha256"] != HEADER_SHA:
        raise ValueError("Wire recipe uses a different Olala checkpoint")
    layers = payload.get("layer_expert_ids")
    weights = {layer: ranges.expert_pair(layer) for layer in (layers or [payload["layer"]])}
    books = {key: value.float().to(device) for key, value in payload.get("books", {}).items()}
    differences = []
    for key, matrix in payload["matrices"].items():
        expert, role = key.split("/")
        index = int(expert)
        layer = index // 256 if layers else payload["layer"]
        weight = weights[layer][("up", "down").index(role)][index % 256].to(device)
        rebuild_matrix(matrix, weight, books)
        for name, reference in metadata["indices"][key].items():
            if list(matrix[name].shape) != reference["shape"]:
                raise ValueError(f"Wire tensor shape mismatch: {key}/{name}")
            if tensor_sha(matrix[name]) != reference["sha256"]:
                differences.append(f"{key}/{name}")
    if differences and not allow_index_differences:
        raise ValueError(f"{len(differences)} index arrays differ from the CPU artifact")
    tmp = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(output)
    return {"recipe_sha256": sha(recipe), "artifact_sha256": sha(output),
            "artifact_bytes": output.stat().st_size, "source_file_sha256": metadata["source_file_sha256"],
            "source_file_bytes": metadata["source_file_bytes"], "index_mismatches": differences,
            "elapsed_seconds": time.monotonic() - started, "device": str(device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    send = sub.add_parser("export")
    send.add_argument("source", type=Path)
    send.add_argument("output", type=Path)
    restore = sub.add_parser("restore")
    restore.add_argument("recipe", type=Path)
    restore.add_argument("output", type=Path)
    restore.add_argument("--ranges", type=Path, required=True)
    restore.add_argument("--device", default="cpu")
    restore.add_argument("--allow-index-differences", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.action == "export":
        result = export_package(args.source, args.output)
        result.pop("indices")
    else:
        result = restore_package(args.recipe, args.output, Ranges(args.ranges), torch.device(args.device),
                                 args.allow_index_differences)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
