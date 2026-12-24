"""Bind only cal execution to independently verified local Olala archives."""
import argparse
import json
from pathlib import Path, PureWindowsPath

import torch

from .canonical_codec import SCHEMA, payload_hash
from .freeze import recipe, write
from .weights import sha


def bind(args):
    native = json.loads(args.native_selection.read_bytes())
    a = json.loads(args.a_selection.read_bytes())
    original = json.loads(args.native_plan.read_bytes())
    original_a = json.loads(args.a_plan.read_bytes())
    docs = json.loads(args.documents.read_bytes())
    if (sha(args.native_plan) != native["cal_plan_sha256"] or sha(args.a_plan) != a["cal_plan_sha256"]
            or docs["split"] != "cal" or original["documents_sha256"] != sha(args.documents)
            or original_a["documents_sha256"] != sha(args.documents)):
        raise ValueError("CPU cal inputs must match both frozen GPU cal corpora and plans")
    manifest = json.loads(args.canonical_manifest.read_bytes())
    windows = json.loads(args.canonical_windows.read_bytes())
    if (manifest["schema"] != SCHEMA or windows["schema"] != SCHEMA
            or manifest["native_selection_sha256"] != sha(args.native_selection)
            or windows["side"] != "windows" or windows["manifest_sha256"] != sha(args.canonical_manifest)):
        raise ValueError("Windows content report differs from approved Olala manifest")
    available = {**native["arms"], **a["arms"]}
    names = args.arm or sorted(available)
    if len(set(names)) != len(names) or "native" not in names or not set(names) <= available.keys():
        raise ValueError("Specify distinct approved arms including the native baseline")
    artifacts = {}
    arms = {}
    for name in names:
        source = original_a if name in a["arms"] and name != "native" else original
        layers = source["arms"][name]
        if recipe(layers) != available[name]:
            raise ValueError(f"GPU recipe differs from approved arm {name}")
        local = []
        for item in layers:
            filename = PureWindowsPath(item["artifact"]).name
            path = (args.a_root if source is original_a else args.native_root) / filename
            path = path.resolve()
            if item["sha256"] not in artifacts:
                physical = sha(path)
                binding = dict(approved_windows_sha256=item["sha256"], local_archive_sha256=physical)
                if source is original_a:
                    if physical != item["sha256"]:
                        raise ValueError(f"A archive SHA differs for {filename}")
                else:
                    row = windows["results"][filename]
                    if row["physical_sha256"] != item["sha256"] or payload_hash(path)["canonical_sha256"] != row["canonical_sha256"]:
                        raise ValueError(f"Local content differs from the approved Windows payload: {filename}")
                    binding["canonical_sha256"] = row["canonical_sha256"]
                binding["local_bytes"] = path.stat().st_size
                artifacts[item["sha256"]] = binding
            digest = artifacts[item["sha256"]]["local_archive_sha256"]
            local.append({**item, "artifact": str(path), "sha256": digest})
        arms[name] = local
    write(args.output, dict(
        revision=original["revision"], metric=original["metric"], documents_sha256=sha(args.documents),
        split="cal", arms=arms, device="cpu", tiled=True,
        identity_binding=dict(native_selection_sha256=sha(args.native_selection),
                              a_selection_sha256=sha(args.a_selection),
                              canonical_manifest_sha256=sha(args.canonical_manifest),
                              canonical_windows_sha256=sha(args.canonical_windows), artifacts=artifacts),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-selection", type=Path, required=True)
    parser.add_argument("--a-selection", type=Path, required=True)
    parser.add_argument("--native-plan", type=Path, required=True)
    parser.add_argument("--a-plan", type=Path, required=True)
    parser.add_argument("--canonical-manifest", type=Path, required=True)
    parser.add_argument("--canonical-windows", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--a-root", type=Path, required=True)
    parser.add_argument("--arm", action="append")
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    bind(parser.parse_args())


if __name__ == "__main__":
    main()
