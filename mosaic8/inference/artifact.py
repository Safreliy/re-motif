"""Persist compact encoders and small masks. The former need no source model."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .benchmark import inventory
from .compact import encode
from .quant import QuantLinear
from .mask_delta import read_mask

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    t = time.perf_counter()
    torch.save(obj, tmp)
    tmp.replace(path)
    sec = time.perf_counter()-t
    return dict(file=str(path), bytes=path.stat().st_size, sha256=sha256(path), write_s=sec)


def recipe(model, manifest, path, map_hash=None, gains=None, factors=None):
    """Bitset and final output bias per trimmed layer, applied after baking a map."""
    rows = []
    for record in manifest["layers"]:
        i, n = record["layer"], record["before"]
        keep = np.ones(n, dtype=np.uint8)
        keep[record["removed"]] = 0
        bias = model.encoder.layer[i].output.dense.bias.detach().cpu().clone()
        rows.append((i, n, torch.from_numpy(np.packbits(keep)), bias))
    data = dict(revision=REVISION, rows=rows, map_sha256=map_hash)
    if gains:
        data["gains"] = gains
    if factors:
        data["factors"] = factors
    return write(path, data)


@torch.no_grad()
def load_compact(model, path, map_path=None, original_bias=None, base_path=None):
    """Load a saved bitset on the dense FP16 model. Destructive.

    For an explicit overlay experiment, supply all pre-map recipient biases.
    This permits overlap but transfers the original correction without refitting.
    """
    obj = read_mask(path, base_path)
    overlap = set()
    if obj["revision"] != REVISION:
        raise ValueError("Unknown model revision")
    if obj["map_sha256"] != (sha256(map_path) if map_path else None):
        if obj["map_sha256"] is not None or not map_path:
            raise ValueError("Use the same baked map as during mask fitting")
        spec = torch.load(map_path, weights_only=True, map_location="cpu")
        if spec.get("trained_compact_sha256") and spec["trained_compact_sha256"] != sha256(path):
            raise ValueError("This map was trained on a different prefix mask")
        overlap = set(spec["layers"]) & {i for i, *_ in obj["rows"]}
        if "parent" in spec or (overlap and original_bias is None):
            raise ValueError("A shared mask requires disjoint mapped and trimmed layers")
    for i, n, bits, bias in obj["rows"]:
        layer = model.encoder.layer[i]
        w1, w2 = layer.intermediate.dense, layer.output.dense
        if w2.in_features != n or w2.weight.dtype != bias.dtype:
            raise ValueError("Expected pre-pruning shape and dtype")
        kept = np.unpackbits(bits.numpy(), count=n).nonzero()[0]
        indices = torch.tensor(kept, dtype=torch.long, device=w1.weight.device)
        a = nn.Linear(w1.in_features, len(kept), dtype=w1.weight.dtype, device=w1.weight.device)
        b = nn.Linear(len(kept), w2.out_features, dtype=w2.weight.dtype, device=w2.weight.device)
        a.weight.copy_(w1.weight.index_select(0, indices))
        a.bias.copy_(w1.bias.index_select(0, indices))
        b.weight.copy_(w2.weight.index_select(1, indices))
        if "gains" in obj:
            b.weight.mul_(obj["gains"][i].to(b.weight.device))
        if "factors" in obj:
            left, right = (t.to(b.weight.device).float() for t in obj["factors"][i])
            b.weight.copy_(b.weight.float()+right@left)
        if i in overlap:
            correction = bias.to(b.bias.device).float() - original_bias[i].float()
            b.bias.copy_(w2.bias.float() + correction)
        else:
            b.bias.copy_(bias)
        layer.intermediate.dense, layer.output.dense = a.eval(), b.eval()
    return model


@torch.no_grad()
def export_model(model, path, probe):
    """Self-contained checkpoint with config, prior to QKV fusion. Probe is separate."""
    dense = model.encoder.layer[0].output.dense
    bits = getattr(dense, "bits", None)
    widths = [] if bits else [layer.output.dense.in_features for layer in model.encoder.layer]
    info = write(path, dict(revision=REVISION, config=model.config.to_json_string(use_diff=False),
                            bits=bits, group=getattr(dense, "group", None), widths=widths,
                            state=model.state_dict()))
    info.update(inventory(model))
    info["probe"] = write(str(path)+".probe", dict(batch={k:v.cpu() for k,v in probe.items()},
                                                  target=encode(model, probe).cpu()))
    return info


def read_model(path, device="cuda"):
    """Fresh process from local .pt only. Quantized states keep backend-specific layout."""
    from transformers import AutoModel, XLMRobertaConfig
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["revision"] != REVISION:
        raise ValueError("Unknown model revision")
    config = XLMRobertaConfig.from_dict(json.loads(data["config"]))
    state = data["state"]
    dtype = state["embeddings.word_embeddings.weight"].dtype
    model = AutoModel.from_config(config, dtype=dtype, attn_implementation="sdpa")
    for i, layer in enumerate(model.encoder.layer):
        if data["bits"]:
            for name in ("intermediate", "output"):
                prefix = f"encoder.layer.{i}.{name}.dense."
                mod = QuantLinear.from_state(state, prefix, data["bits"], data["group"])
                getattr(layer, name).dense = mod
        else:
            n, h = data["widths"][i], config.hidden_size
            layer.intermediate.dense = nn.Linear(h, n, dtype=dtype)
            layer.output.dense = nn.Linear(n, h, dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to(device)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = {}
    for path in args.files:
        t = time.perf_counter()
        model = read_model(path)
        torch.cuda.synchronize()
        load_s = time.perf_counter()-t
        target = torch.load(str(path)+".probe", weights_only=True, map_location="cuda")
        y = encode(model, target["batch"])
        diff = (y-target["target"]).abs().max().item()
        x = dict(load_s=load_s, max_abs=diff, sha256=sha256(path), bytes=path.stat().st_size,
                 **inventory(model))
        print(path, x, flush=True)
        results[str(path)] = x
        args.out.write_text(json.dumps(results, indent=2), encoding="utf8")
        del model
        if diff != 0:
            raise RuntimeError("Reloaded model differs from the saved probe")


if __name__ == "__main__":
    main()
