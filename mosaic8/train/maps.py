"""Static FFN adaptation. Saved tensors are always relative to one frozen base."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import torch
from torch import nn


REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
FORMAT = "m8.query.v1"


def restore_model(model):
    """Remove any previous specialization, including private extra neurons."""
    for i, (up, down) in getattr(model, "_m8_backup", {}).items():
        layer = model.encoder.layer[i]
        layer.intermediate.dense, layer.output.dense = up, down
    if hasattr(model, "_m8_backup"):
        del model._m8_backup
    return model


def _linear(w, b, ref):
    # Avoid initializing large matrices, and avoid consuming random numbers.
    with torch.device("meta"):
        out = nn.Linear(w.shape[1], w.shape[0])
    out.weight = nn.Parameter(w.to(ref).contiguous(), requires_grad=False)
    out.bias = nn.Parameter(b.to(ref).contiguous(), requires_grad=False)
    return out.eval()


def multiplicity(local, gains, width):
    """Identical nonlinear calls add linearly. Aggregate before multiplying W_out."""
    n = local.numel()
    counts = torch.bincount(local, minlength=n).float()
    return (counts * gains).repeat_interleave(width)


def _bake(layer, i, width, params, frozen):
    up, down = layer.intermediate.dense, layer.output.dense
    new_up = any(k in params for k in ("pre","A1","in","cross"))
    w1, b1 = (up.weight.float(), up.bias.float()) if new_up else (up.weight, up.bias)
    w2 = down.weight.float() if set(params) != {"shift"} else down.weight
    b2 = down.bias.float() if ("shift" in params or "post" in params) else down.bias
    d = w1.shape[0]
    if d % width:
        raise ValueError("width must divide the FFN expansion")
    g = d // width
    p = {k: v.to(device=w1.device, dtype=torch.float32) for k, v in params.items()}
    if "cross" in p:
        # Capture every source before replacing any target. Reciprocal routes
        # must never read weights already modified by an earlier layer.
        w1,b1,w2 = w1.clone(),b1.clone(),w2.clone()
        p.pop("route")
        addresses = params["route"].tolist()
        if len(addresses) != g:
            raise ValueError("cross route size")
        for j,addr in enumerate(addresses):
            source,k = divmod(addr,g)
            if source==i and k==j:
                continue
            if source < 0 or source >= len(frozen):
                raise ValueError("cross source out of range")
            src_up,src_down = frozen[source]
            recv = slice(j*width,(j+1)*width)
            send = slice(k*width,(k+1)*width)
            w1[recv] = src_up.weight[send]
            b1[recv] = src_up.bias[send]
            w2[:,recv] = src_down.weight[:,send]
    if "route" in p or "gain" in p:
        idx = torch.arange(g, device=w1.device)
        if "route" in p:
            idx = p["route"].long() - i * g
            if idx.shape != (g,) or not bool(((idx >= 0) & (idx < g)).all()):
                raise ValueError("invalid layer-local route")
        gains = p.get("gain", w2.new_ones(g))
        weights = multiplicity(idx, gains, width)
        if "group" in p:
            weights = weights[::width].index_select(0, p["group"].long())
        w2 = w2 * weights
    if "scale" in p:
        w2 = w2 * p["scale"]
    if "pre" in p:
        w1 = w1 * p["pre"]
        w2 = w2 * p["post"][:, None]
        b2 = b2 * p["post"]
    if "shift" in p:
        b2 = b2 + p["shift"]
    if "A1" in p:
        w1 = w1 + p["B1"] @ p["A1"]
        w2 = w2 + p["B2"] @ p["A2"]
    if "in" in p:
        if "slot" in p:
            start = int(p["slot"])
            end = start + p["in"].size(0)
            w1, b1, w2 = w1.clone(), b1.clone(), w2.clone()
            w1[start:end], b1[start:end] = p["in"], p["bias"]
            w2[:, start:end] = p["out"]
        else:
            w1 = torch.cat((w1, p["in"]))
            b1 = torch.cat((b1, p["bias"]))
            w2 = torch.cat((w2, p["out"]), dim=1)
    return (_linear(w1, b1, up.weight) if new_up else up,
            _linear(w2, b2, down.weight))


@torch.no_grad()
def apply_map(model, path: str | Path | dict):
    """Replace the active map. Run on a clean eval AutoModel before any pruning.

    Caller must supply the documented revision of BGE-M3. No downloads or
    additional checkpoint lookups. The previous map never enters the new bake.
    """
    spec = path if isinstance(path, dict) else torch.load(
        path, weights_only=True, map_location="cpu")
    if spec["format"] != FORMAT or spec["revision"] != REVISION:
        raise ValueError("incompatible domain map")
    if "codec" in spec:
        from .codec import decode_map
        spec = decode_map(spec)
    restore_model(model)
    model._m8_backup = {}
    try:
        if "parent" in spec:
            # Shared B map, inline to allow loading an artifact outside its run
            # directory. Costs count it too. Preserve the clean base for swaps.
            from mosaic8.bank import bake
            parent = spec["parent"]
            for i, layer in enumerate(model.encoder.layer):
                a, b = layer.intermediate.dense, layer.output.dense
                model._m8_backup[i] = (a, b)
                layer.intermediate.dense, layer.output.dense = deepcopy(a), deepcopy(b)
            bake(model, parent["routes"].long(), parent.get("gains"))
        frozen = [(l.intermediate.dense,l.output.dense) for l in model.encoder.layer]
        for i, params in spec["layers"].items():
            layer = model.encoder.layer[i]
            model._m8_backup.setdefault(i, (layer.intermediate.dense, layer.output.dense))
            layer.intermediate.dense, layer.output.dense = _bake(
                layer, i, spec["width"], params, frozen)
    except Exception:
        restore_model(model)
        raise
    return model.eval()


def retained_bytes(model):
    """Device tensor bytes held solely for reversibility, outside state_dict."""
    live = {v.data_ptr() for v in model.parameters()}
    retained = {}
    for pair in getattr(model, "_m8_backup", {}).values():
        for mod in pair:
            for p in mod.parameters():
                if p.data_ptr() not in live:
                    retained[p.data_ptr()] = p.numel() * p.element_size()
    return sum(retained.values())
