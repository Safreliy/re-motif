"""Training-only B surrogates. Forward values are the deployed hard weights."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from a_inputs import digest
from a_restore import restore
from b_codec import (ADDRESS, LOW_RANK, RANKS, address_payload, canonical, decode_dense,
                     decode_lora_standalone, decode_patch, dense_bytes, factor_delta,
                     lora_standalone, paid_patch)
from codec_s17 import capture, encode, fp_bytes
from model_s17 import RoutedLinear, gather, materialize, stored_fp16


class ProjectedLinear(RoutedLinear):
    def __init__(self, source):
        super().__init__(source.ids, source.base_scale, learned=False)
        self.residual = nn.Parameter(torch.zeros(*self.ids.shape, 2))

    def forward(self, features, book, track_residual):
        vectors = gather(book, self.ids)
        vectors = vectors + (self.residual - self.residual.detach())
        return F.linear(features, materialize(vectors, self.scale()))


class LowRankLinear(nn.Module):
    def __init__(self, layer, rank, rng):
        super().__init__()
        self.weight = layer.weight
        out_features, in_features = self.weight.shape
        self.left = nn.Parameter(torch.zeros(out_features, rank))
        bound = 1 / math.sqrt(in_features)
        self.right = nn.Parameter(torch.empty(rank, in_features).uniform_(-bound, bound,
                                                                          generator=rng))

    def forward(self, features):
        delta = factor_delta(stored_fp16(self.left), stored_fp16(self.right))
        return F.linear(features, self.weight + delta)


def build_arm(arm, donor_path, base, seed):
    model, _, _ = canonical(base)
    if arm == "full":
        model.requires_grad_(True)
        return model
    if arm == "low_rank":
        model.requires_grad_(False)
        rng = torch.Generator().manual_seed(seed + 190000)
        for path, rank in RANKS.items():
            parent, _, name = path.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            setattr(owner, name, LowRankLinear(getattr(owner, name), rank, rng))
        return model

    model, _ = restore(donor_path, digest(base), learned=True)
    if arm == "projected":
        for _, owner, name in model.projections():
            setattr(owner, name, ProjectedLinear(getattr(owner, name)))
    else:
        # High-confidence initial address, with a soft gradient across all candidates.
        for part in model.projection_modules():
            with torch.no_grad():
                part.logits.copy_(0.25 * F.one_hot(part.ids, 16).float())
    model.requires_grad_(False)
    for part in model.projection_modules():
        (part.residual if arm == "projected" else part.logits).requires_grad_(True)
    return model


@torch.no_grad()
def project(model, penalty, residual_clip):
    books = model.books_for_forward()
    changes = 0
    for part, book in zip(model.projection_modules(), books, strict=True):
        current = gather(book, part.ids)
        aimed = current + part.residual
        distance = book.square().sum(-1).unsqueeze(-2) - 2 * (aimed @ book.transpose(-2, -1))
        candidate = distance.argmin(-1)
        move = gather(book, candidate) - current
        move_cost = move.square().sum(-1)
        accept = 2 * (part.residual * move).sum(-1) > (1 + penalty) * move_cost
        revised = torch.where(accept, candidate, part.ids)
        changes += int((revised != part.ids).sum())
        part.ids.copy_(revised)
        part.residual.sub_(move * accept.unsqueeze(-1))
        spread = (book - book.mean(-2, keepdim=True)).square().mean((-2, -1)).sqrt()
        bound = residual_clip * spread[:, :, None, None]
        part.residual.clamp_(-bound, bound)
    return changes


def tensor_digest(value):
    return digest(value.detach().contiguous().numpy().tobytes())


def same_tensor_bits(left, right):
    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.detach().contiguous().view(torch.uint8),
                            right.detach().contiguous().view(torch.uint8)))


def frozen_fingerprints(model, arm):
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    mutable_ids = arm in ("projected", "ste")
    return {name: tensor_digest(value) for name, value in model.state_dict().items()
            if name not in trainable and not (mutable_ids and name.endswith(".ids"))}


def optimizer_ledger(optimizer, names, updates):
    state = optimizer.state
    if set(state) != set(names):
        raise ValueError("AdamW state covers something other than the declared trainable parameters")
    ledger = {}
    for parameter, items in state.items():
        if int(items["step"].item()) != updates:
            raise ValueError(f"AdamW step mismatch: {names[parameter]}")
        for name, value in items.items():
            ledger[name] = ledger.get(name, 0) + value.numel() * value.element_size()
    return {"tensor_bytes": ledger, "total_tensor_bytes": sum(ledger.values()),
            "parameter_tensors": len(names), "parameter_scalars": sum(p.numel() for p in names),
            "steps_each": updates, "parameter_names": list(names.values())}


@torch.no_grad()
def export_arm(model, arm, base, base_pack, sections, probe):
    if arm in ("projected", "ste"):
        standalone, ledger = encode(capture(model))
        payload = address_payload(base, standalone, sections)
        patch = paid_patch(base, standalone, ADDRESS, payload)
        standalone_model, package, decoded_ledger = canonical(standalone)
        patched, rebuilt = decode_patch(base, patch, expected_method=ADDRESS)
        if rebuilt != standalone or decoded_ledger != ledger:
            raise ValueError("B address roundtrip disagreeing with standalone")
        changed_ids = int((package.codes != base_pack.codes).sum())
        if not torch.equal(package.codes, model.hard_ids()):
            raise ValueError("B address export changed hard codes")
    elif arm == "low_rank":
        payload = b"".join(fp_bytes(getattr(model.get_submodule(path), name), "<f2")
                           for path in RANKS for name in ("left", "right"))
        trained = model.state_dict()
        dense, _, _ = canonical(base)
        for name, value in dense.state_dict().items():
            if not torch.equal(value, trained[name]):
                raise ValueError(f"B low-rank modified frozen weight {name}")
        from b_codec import install_factors
        target = dense_bytes(install_factors(dense, payload))
        patch = paid_patch(base, target, LOW_RANK, payload)
        patched, rebuilt = decode_patch(base, patch, expected_method=LOW_RANK)
        standalone = lora_standalone(base, patch)
        standalone_model = decode_lora_standalone(standalone)
        if rebuilt != target or dense_bytes(standalone_model) != target:
            raise ValueError("B low-rank roundtrip disagreeing with standalone")
        ledger = {"standalone_header": len(standalone) - len(base) - len(patch),
                  "base": len(base), "patch": len(patch)}
        changed_ids = 0
    else:
        standalone = dense_bytes(model)
        patched = standalone_model = decode_dense(standalone)
        if dense_bytes(standalone_model) != standalone:
            raise ValueError("B dense roundtrip")
        ledger = {"header": 8, "fp32_tensors": len(standalone) - 8}
        patch, changed_ids = None, None

    live = model(probe)
    if not (same_tensor_bits(live, patched(probe))
            and same_tensor_bits(live, standalone_model(probe))):
        raise ValueError("B exported hard logits differ from the training model")
    return standalone, patch, standalone_model, {
        "standalone_sections": ledger, "changed_addresses_vs_base": changed_ids,
        "hard_logits_sha256": tensor_digest(live), "roundtrip_exact": True,
        "standalone_hard_logits_exact": True,
    }
