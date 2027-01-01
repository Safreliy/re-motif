"""S19 real Qwen3 panels, physical overlays, and causal next-token scoring."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import struct
from time import monotonic

from a_inputs import bind_inputs, digest

HERE = Path(__file__).resolve().parent
QWEN = Path("data/qwen").resolve()
PROTOCOL = HERE / "d_protocol.json"
MAGIC = b"S19D1"


def protocol():
    return json.loads(PROTOCOL.read_text())


def start(cfg):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false",
                      MOSAIC_S18_DEADLINE_UTC=cfg["deadline_utc"])
    bind_inputs()
    from runtime_s17 import initialize
    return initialize()


def load_model(cfg):
    from runtime_s17 import guard, sha
    for name, want in cfg["model_sha256"].items():
        if sha(QWEN / name) != want:
            raise ValueError(f"Pinned Qwen3 artifact mismatch: {name}")
    import torch
    from tokenizers import Tokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    model = Qwen3ForCausalLM.from_pretrained(QWEN, local_files_only=True,
                                           dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                           use_cache=False)
    model.requires_grad_(False).eval()
    if any(p.dtype != torch.bfloat16 or p.device.type != "cpu" for p in model.parameters()):
        raise ValueError("Unexpected Qwen3 parameter placement")
    if not 0 <= cfg["layer_zero_based"] < len(model.model.layers):
        raise ValueError("Unrecognized Qwen3 layer")
    guard()
    return model, Tokenizer.from_file(str(QWEN / "tokenizer.json"))


@dataclass(frozen=True)
class Window:
    doc: str
    group: str
    fingerprint: str
    tokens: object


def grid(tokenizer, cfg, domain, split, auth=None):
    import torch
    from panel_s19 import load

    access = {} if auth is None else {"lock_path": auth[0], "fixed_sha": auth[1]}
    rows = load(domain, split, **access)
    width = cfg["window_targets"]
    windows = []
    for key, group, raw in rows:
        doc = digest(key.encode())
        group_hash = digest(group.encode())
        tokens = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False).ids
        for offset in range(0, len(tokens) - width, width):
            ids = tokens[offset:offset + width + 1]
            fingerprint = digest(struct.pack(f"<{width + 1}I", *ids))
            windows.append(Window(doc, group_hash, fingerprint, torch.tensor(ids)))
    return windows, ({digest(key.encode()) for key, _, _ in rows},
                     {digest(group.encode()) for _, group, _ in rows})


def unique(windows, exclude, seen=None):
    seen = set() if seen is None else seen
    retained = []
    for win in windows:
        if win.fingerprint not in seen and win.fingerprint not in exclude:
            retained.append(win)
            seen.add(win.fingerprint)
    return retained


def sample_panel(windows, cap):
    groups = defaultdict(lambda: defaultdict(list))
    for win in sorted(windows, key=lambda x: digest(f"S19-D-panel-v1/{x.fingerprint}".encode())):
        groups[win.group][win.doc].append(win)
    chapter_order = sorted(groups)
    doc_order = {chapter: sorted(group) for chapter, group in groups.items()}
    output = []
    for sweep in range(max((len(rows) for group in groups.values() for rows in group.values()), default=0)):
        for rank in range(max(map(len, doc_order.values()), default=0)):
            for chapter in chapter_order:
                docs = doc_order[chapter]
                if rank < len(docs):
                    choices = groups[chapter][docs[rank]]
                    if sweep < len(choices):
                        output.append(choices[sweep])
                        if len(output) == cap:
                            return output
    return output


def panel_metadata(windows):
    return {
        "windows": len(windows),
        "documents": len({w.doc for w in windows}),
        "groups": len({w.group for w in windows}),
        "ordered_window_hashes_sha256": digest(b"".join(bytes.fromhex(w.fingerprint) for w in windows)),
    }


def panels(tokenizer, cfg, *, pilot=False, auth=None):
    splits = ("train",) if pilot else (("train", "dev") if auth is None else ("train", "dev", "eval"))
    grids, ids, hashes = {}, {}, {}
    domains = cfg["score_domains"]
    for split in splits:
        for domain in domains:
            key = split, domain
            grids[key], ids[key] = grid(tokenizer, cfg, domain, split, auth)
            hashes[key] = {w.fingerprint for w in grids[key]}
            for preceding in splits[:splits.index(split)]:
                if any(a & b for a, b in zip(ids[key], ids[preceding, domain], strict=True)):
                    raise ValueError("Document/chapter crosses the S19 split")
    audit = {
        f"{a}/{x}__{b}/{y}": len(hashes[a, x] & hashes[b, y])
        for i, a in enumerate(splits) for b in splits[i + 1:] for x in domains for y in domains
    }
    train = grids["train", cfg["train_domain"]]
    if pilot:
        held = sample_panel(unique(train, ()), 4)
        return unique(train, {w.fingerprint for w in held}), {cfg["train_domain"]: held}, audit
    reserved = set().union(*(hashes["dev", domain] for domain in domains))
    train = unique(train, reserved)
    score_split = splits[-1]
    excluded = set().union(*(hashes["train", domain] for domain in domains))
    if score_split == "eval":
        excluded |= reserved
    test, seen = {}, set()
    for domain in domains:
        clean = unique(grids[score_split, domain], excluded, seen)
        cap = cfg[f"{score_split}_windows_per_domain"]
        test[domain] = sample_panel(clean, cap)
        if not test[domain] or any(w.fingerprint in excluded for w in test[domain]):
            raise ValueError("Scored window panel is empty or overlaps preceding splits")
        audit[domain] = {
            "grid": panel_metadata(grids[score_split, domain]),
            "post_exclusion": panel_metadata(clean),
            "scored": panel_metadata(test[domain]),
        }
    return train, test, audit


def tiled(tensor, cfg):
    return tensor.float().reshape(-1, cfg["tile_width"])


def nearest(samples, centers):
    return (samples @ (2 * centers.T) - centers.square().sum(-1)).argmax(-1)


def fitted_bank(native, cfg):
    import torch

    values = tiled(native, cfg)
    scales = values.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-7).half()
    unit = values / scales.float()
    rng = torch.Generator().manual_seed(cfg["bank_fit_seed"])
    sample = unit[torch.randperm(len(unit), generator=rng)[:cfg["bank_fit_sample_tiles"]]]
    k = cfg["bank_entries"]
    centers = sample[torch.randperm(len(sample), generator=rng)[:k]].clone()
    for _ in range(cfg["bank_fit_iterations"]):
        assignment = nearest(sample, centers)
        indicator = torch.nn.functional.one_hot(assignment, k).float()
        count = indicator.sum(0).unsqueeze(1)
        means = indicator.T @ sample / count.clamp_min(1)
        centers = torch.where(count > 0, means, centers)
    centers = centers.half()
    return centers, scales, nearest(unit, centers.float())


def nibble(ids):
    ids = ids.numpy().astype("uint8")
    if len(ids) % 2 or ids.max() >= 16:
        raise ValueError("Invalid four-bit addresses")
    return (ids[::2] | (ids[1::2] << 4)).tobytes()


def un_nibble(raw):
    import numpy as np
    import torch

    packed = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty(len(raw) * 2, dtype=np.int64)
    out[::2] = packed & 15
    out[1::2] = packed >> 4
    return torch.from_numpy(out)


def packed_tensor(tensor):
    return tensor.detach().numpy().astype("<f2", copy=False).tobytes()


def unpacked_tensor(raw, shape):
    import numpy as np
    import torch

    return torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy()).reshape(shape)


def payload(kind, parent, dims, sections):
    header = json.dumps({"kind": kind, "parent_sha256": parent,
                         "dims": dims, "sections": {k: len(v) for k, v in sections.items()}},
                        separators=(",", ":")).encode()
    return MAGIC + struct.pack("<I", len(header)) + header + b"".join(sections.values())


def unpack(raw, kind, parent, dims):
    if raw[:len(MAGIC)] != MAGIC or len(raw) < 9:
        raise ValueError("Qwen overlay header mismatch")
    end = 9 + struct.unpack_from("<I", raw, 5)[0]
    header = json.loads(raw[9:end])
    if (header["kind"], header["parent_sha256"], header["dims"]) != (kind, parent, dims):
        raise ValueError("Qwen overlay kind, parent or shape mismatch")
    sections = {}
    for key, size in header["sections"].items():
        if type(size) is not int or size <= 0 or end + size > len(raw):
            raise ValueError("Qwen overlay section length mismatch")
        sections[key] = raw[end:end + size]
        end += size
    if end != len(raw):
        raise ValueError("Qwen overlay trailing data")
    return sections


def write_payload(scratch, name, raw):
    from runtime_s17 import guard

    guard(extra=len(raw))
    path = scratch / name
    with path.open("xb") as stream:
        stream.write(raw)
    return {"scratch_relative_path": str(path.relative_to(scratch.parent)),
            "bytes": len(raw), "sha256": digest(raw)}


def read_payload(scratch, descriptor):
    from runtime_s17 import scratch_path

    path = scratch_path(scratch / descriptor["scratch_relative_path"])
    raw = path.read_bytes()
    if len(raw) != descriptor["bytes"] or digest(raw) != descriptor["sha256"]:
        raise ValueError("Frozen Qwen overlay payload digest mismatch")
    return raw


def adamw_bytes(optim):
    return sum(t.numel() * t.element_size() for state in optim.state.values()
               for t in state.values() if hasattr(t, "numel"))


def tensor_sha(tensor):
    import torch

    return digest(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())


class Mount:
    """Modify only specified BF16 rows, with exact deploy/restore from byte files."""

    def __init__(self, model, cfg):
        import torch
        self.model = model
        self.cfg = cfg
        mlp = model.model.layers[cfg["layer_zero_based"]].mlp
        self.parts = [getattr(mlp, name) for name in cfg["projections"]]
        self.rows = cfg["rows_per_projection"]
        self.native = torch.stack([p.weight[:self.rows].clone() for p in self.parts])
        self.shape = tuple(self.native.shape)
        self.dims = [cfg["layer_zero_based"], *self.shape, cfg["tile_width"],
                     cfg["bank_entries"], cfg["lora_rank_per_projection"]]
        self.native_parent = cfg["model_sha256"]["model.safetensors"]
        self.vq_parent = None

    def build(self):
        bank, scales, ids = fitted_bank(self.native, self.cfg)
        return payload("vq", self.native_parent, self.dims,
                       {"bank": packed_tensor(bank), "scales": packed_tensor(scales),
                        "addresses": nibble(ids)})

    def restore_vq(self, vq_raw):
        self.vq_parent = digest(vq_raw)
        sections = unpack(vq_raw, "vq", self.native_parent, self.dims)
        self.bank = unpacked_tensor(sections["bank"], (self.cfg["bank_entries"], self.cfg["tile_width"])).float()
        self.ids = un_nibble(sections["addresses"])
        self.scales = unpacked_tensor(sections["scales"], (len(self.ids), 1)).float()
        self.vq = self.by_address(self.ids)
        self.bank_sections = section_sizes(vq_raw, sections)

    def by_address(self, ids):
        return (self.bank[ids] * self.scales).reshape(self.shape).bfloat16()

    def serialize_patch(self, kind, state):
        if kind == "address":
            sections = {"addresses": nibble(state)}
        else:
            sections = {"A": packed_tensor(state[0]), "B": packed_tensor(state[1])}
        parent = self.native_parent if kind == "native_lora" else self.vq_parent
        return payload(kind, parent, self.dims, sections)

    def deploy_patch(self, kind, raw):
        parent = self.native_parent if kind == "native_lora" else self.vq_parent
        sections = unpack(raw, kind, parent, self.dims)
        if kind == "address":
            weights = self.by_address(un_nibble(sections["addresses"]))
        else:
            rank = self.cfg["lora_rank_per_projection"]
            parts, rows, columns = self.shape
            a = unpacked_tensor(sections["A"], (parts, rank, columns)).float()
            b = unpacked_tensor(sections["B"], (parts, rows, rank)).float()
            base = self.native if kind == "native_lora" else self.vq
            weights = (base.float() + b @ a).bfloat16()
        self.assign(weights)
        return weights, section_sizes(raw, sections)

    def assign(self, values):
        for projection, rows in zip(self.parts, values, strict=True):
            projection.weight[:self.rows].copy_(rows)

    def frozen_hashes(self):
        targeted = {id(layer.weight) for layer in self.parts}
        frozen = {name: tensor_sha(param) for name, param in self.model.named_parameters()
                  if id(param) not in targeted}
        frozen.update({f"tail.{i}": tensor_sha(layer.weight[self.rows:])
                       for i, layer in enumerate(self.parts)})
        return frozen

    def logits(self, tokens):
        return self.model(tokens[:, :-1], use_cache=False).logits


def section_sizes(raw, sections):
    sizes = {name: len(part) for name, part in sections.items()}
    return {"header": len(raw) - sum(sizes.values()), **sizes}


def losses(logits, tokens):
    from torch.nn import functional as F

    return F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].flatten(),
                           reduction="none").reshape(tokens.shape[0], -1)


class PrefixCache:
    """Reuse only the native causal prefix ending before the mounted MLP."""

    def __init__(self, mount):
        self.mount = mount
        self.model = mount.model
        self.layer = self.model.model.layers[mount.cfg["layer_zero_based"]]
        if self.layer is not self.model.model.layers[-1]:
            raise ValueError("Prefix cache requires the last Qwen3 MLP")
        self.items = {}
        self.training_head = None

    def prefix(self, tokens):
        key = (tuple(tokens.shape), tensor_sha(tokens))
        if key not in self.items:
            import torch

            class PrefixCaptured(Exception):
                pass

            def capture(_module, inputs, output):
                cached.extend((inputs[0].clone(), output.clone()))
                raise PrefixCaptured

            cached = []
            tick = monotonic()
            hook = self.layer.post_attention_layernorm.register_forward_hook(capture)
            try:
                with torch.no_grad():
                    self.model.model(tokens[:, :-1], use_cache=False)
            except PrefixCaptured:
                pass
            finally:
                hook.remove()
            if len(cached) != 2:
                raise RuntimeError("Qwen causal prefix capture failed")
            self.items[key] = (*cached, monotonic() - tick)
        return self.items[key]

    def logits(self, prefix, *, training=False):
        residual, hidden, _ = prefix
        normalized = self.model.model.norm(residual + self.layer.mlp(hidden))
        if training:
            return self.training_head(normalized)
        return self.model.lm_head(normalized)

    def prepare_training(self):
        import torch
        from torch.nn import functional as F

        weight = self.model.lm_head.weight.detach()
        weight_f32 = weight.float()

        class FrozenHead(torch.autograd.Function):
            @staticmethod
            def forward(ctx, hidden):
                return F.linear(hidden, weight)

            @staticmethod
            def backward(ctx, gradient):
                # BF16 operands, FP32 accumulation, then cast the input gradient.
                # Using an explicit float GEMM avoids the CPU BF16 backward fallback.
                return (gradient.float() @ weight_f32).bfloat16()

        self.training_head = FrozenHead.apply


def score(mount, panel, batch_size, cache=None):
    import torch

    started = monotonic()
    docs = {}
    with torch.no_grad():
        for start_at in range(0, len(panel), batch_size):
            subset = panel[start_at:start_at + batch_size]
            tokens = torch.stack([w.tokens for w in subset])
            logits = mount.logits(tokens) if cache is None else cache.logits(cache.prefix(tokens))
            nll = losses(logits, tokens).double().sum(-1).tolist()
            for win, loss in zip(subset, nll, strict=True):
                row = docs.setdefault(win.doc, {"document_sha256": win.doc, "group_sha256": win.group,
                                                "targets": 0, "nll": 0.0})
                row["targets"] += tokens.shape[1] - 1
                row["nll"] += loss
    records = list(docs.values())
    nll = math.fsum(row["nll"] for row in records)
    count = sum(row["targets"] for row in records)
    return {"targets": count, "nll": nll, "nll_per_token": nll / count, "perplexity": math.exp(nll / count),
            "seconds": monotonic() - started, "documents": records}
