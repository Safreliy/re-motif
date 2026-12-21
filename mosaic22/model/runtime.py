"""Load the verified dd5 profile without running a historical CLI."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch


OPEN_BINDING_SHA256 = "8ef2bdc1b7c4bc6b0970603eef66de13187ab08e87d626ce3d15b99e42260bd2"
SIGNATURES_SHA256 = "e04658bdafefecec75e948341e8c754773291d3a66190ce5f27aaee9f16f2163"
BANK_RECIPE_BASE = "mosaic20/d/dp6_protected.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rooted(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside assigned root: {relative}")
    return path


def bound(path, sha256):
    actual = digest(path)
    if actual != sha256:
        raise ValueError(f"SHA256 mismatch for {path.name}: {actual}")
    return path


def token_sha(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def read_rows(path, sha256):
    return [json.loads(line) for line in bound(path, sha256).read_text(encoding="utf-8").splitlines()]


def load(inputs, xx, xix, arm, emit):
    binding = json.loads(bound(inputs / "open-binding.json", OPEN_BINDING_SHA256).read_bytes())
    for name, sha256 in binding["xx_inputs"].items():
        if "reserve" in name.lower() or name.startswith(("mosaic20/audit/", "mosaic20/d/lock/", "data/test")):
            raise ValueError("Closed input in open binding")
        bound(rooted(xx, name), sha256)
    spec = binding["profiles"][arm]
    recipe = json.loads(bound(rooted(xx, spec["recipe"]), spec["sha256"]).read_bytes())
    name, seed = ("dp6_dd5", None) if arm == "dp6" else ("j30_dd5_joint16_shared", 2001)
    if (recipe["model"], recipe["seed"], recipe["profile"]) != (name, seed, "dd5"):
        raise ValueError("Unexpected frozen recipe")
    signatures = json.loads(bound(inputs / "dp6-signatures.json", SIGNATURES_SHA256).read_bytes())
    if recipe.get("nonrouted", signatures["nonrouted"]) != signatures["nonrouted"]:
        raise ValueError("Non-routed lock differs")
    recipe["nonrouted"] = signatures["nonrouted"]
    permitted = {"summaries/d_local.jsonl", "summaries/d_rank.json", "data/train.jsonl"}
    for bank in recipe.get("layers", []):
        bound(rooted(xx, bank["path"]), bank["sha256"])
        permitted.add(bank["path"])

    tokenizer_path = bound(rooted(xix, "model/tokenizer.json"), binding["tokenizer_sha256"])
    sys.path[:0] = [str(xx), str(xix)]
    import torch
    from tokenizers import Tokenizer
    from mosaic20.d import bench, profile_a

    if (Path(bench.__file__).resolve() != rooted(xx, "mosaic20/d/bench.py")
            or Path(profile_a.__file__).resolve() != rooted(xx, "mosaic20/d/profile_a.py")
            or Path(profile_a.v2.__file__).resolve() != rooted(xx, "mosaic20/d/final_a_v2.py")):
        raise ValueError("Unexpected frozen code origin")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if [tokenizer.encode(c, add_special_tokens=False).ids for c in "ABCD"] != [[32], [33], [34], [35]]:
        raise ValueError("Open fixture alphabet token binding")

    def read_path(value):
        if value not in permitted:
            raise ValueError(f"Unexpected read during assembly: {value}")
        return rooted(xx, value)

    torch.manual_seed(19)
    with (torch.no_grad(), patch.object(bench, "Path", read_path),
          patch.object(profile_a.v2, "ROOT", xix),
          patch.object(profile_a.v2, "DP", rooted(xx, BANK_RECIPE_BASE))):
        model, head = profile_a.assemble(recipe, emit, "dd5", recipe_sha=spec["sha256"])
    return model.requires_grad_(False), head.requires_grad_(False), tokenizer, bench, binding, spec, recipe
