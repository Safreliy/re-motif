"""S20 D Qwen3 mount and physical codec.

The local BF16 loader, normalized 4D codebook fitting and hard BF16 projection
overlay follow S19 d_qwen.py and d_train.py. S20 uses two independently fitted
layer banks, new slices, a fixed header, and an exactly paid low-rank term.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import struct
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
QWEN = Path(os.environ.get("S20_QWEN", "inputs/qwen3")).resolve()
CFG = json.loads((ROOT / "d_protocol.json").read_bytes())
HEADER = struct.Struct("<4sBBI32s")
KINDS = {"vq": 1, "address": 2, "lowrank": 3}
ROWS, COLS, TILE = (CFG[key] for key in ("rows", "columns", "tile_width"))
PROJS = len(CFG["projections"])
CODES = CFG["bank_entries"]
RANK = CFG["lowrank"]["dense_rank"]
PART = CFG["lowrank"]["additional_columns"]
TILES = ROWS * COLS // TILE
VQ_BYTES = CODES * TILE * 2 + PROJS * (2 * TILES + TILES // 2)
PATCH_BYTES_PER_PROJ = TILES // 2


def sha(raw):
    return sha256(raw).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def tensor_sha(tensor):
    return sha(tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())


def scratch_root():
    loc = Path(os.environ["S8_SCRATCH"])
    if (loc != Path("/tmp") / ("s8-" + os.environ["ORCH_RUN_ID"])
            or loc.is_symlink() or loc.stat().st_uid != os.geteuid()
            or os.environ.get("OMP_NUM_THREADS") != "2"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise RuntimeError("S20 D needs this run's admitted CPU slot")
    return loc.resolve()


def guard(extra=0):
    root = scratch_root()
    usage = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if usage + extra > CFG["limits"]["scratch_bytes"] or rss >= CFG["limits"]["rss_bytes"]:
        raise RuntimeError(f"Resource limit: RSS {rss}, scratch {usage} plus {extra}")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(CFG["compute_cutoff"]):
        raise TimeoutError("S20 computation cutoff")
    resident_pages = int(Path("/proc/self/statm").read_bytes().split()[1])
    return dict(peak_rss_bytes=rss, current_rss_bytes=resident_pages * os.sysconf("SC_PAGE_SIZE"),
                run_scratch_bytes=usage, torch_threads=torch.get_num_threads())


def configure():
    scratch_root()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    guard()


def load_model():
    from tokenizers import Tokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    start = monotonic()
    pinned = {name: sha_file(QWEN / name) for name in CFG["model_sha256"]}
    if pinned != CFG["model_sha256"]:
        raise ValueError("Qwen3 pinned artifacts changed")
    verified = monotonic() - start
    start = monotonic()
    model = Qwen3ForCausalLM.from_pretrained(
        QWEN, local_files_only=True, dtype=torch.bfloat16,
        low_cpu_mem_usage=True, use_cache=False)
    model.requires_grad_(False).eval()
    if (any(param.device.type != "cpu" or param.dtype != torch.bfloat16 for param in model.parameters())
            or len(model.model.layers) != 28):
        raise ValueError("Unexpected Qwen3 placement or layer count")
    tokenizer = Tokenizer.from_file(str(QWEN / "tokenizer.json"))
    meta = dict(model=CFG["model"], revision=CFG["revision"], hashes=pinned,
                hash_verify_seconds=verified, model_and_tokenizer_load_seconds=monotonic() - start,
                source_model_file_bytes=(QWEN / "model.safetensors").stat().st_size,
                config_bytes=(QWEN / "config.json").stat().st_size,
                tokenizer_bytes=(QWEN / "tokenizer.json").stat().st_size,
                model_parameters=model.num_parameters(), dtype="bfloat16", resource=guard())
    return model, tokenizer, meta


def nearest(samples, centers):
    return (samples @ (2 * centers.T) - centers.square().sum(-1)).argmax(-1)


def fit_bank(native, layer):
    values = native.float().reshape(-1, TILE)
    scales = values.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-7).half()
    unit = values / scales.float()
    generator = torch.Generator().manual_seed(CFG["bank_fit_seed"] + layer)
    sample = unit[torch.randperm(len(unit), generator=generator)[:CFG["bank_fit_sample_tiles"]]]
    centers = sample[torch.randperm(len(sample), generator=generator)[:CODES]].clone()
    for _ in range(CFG["bank_fit_iterations"]):
        selection = F.one_hot(nearest(sample, centers), CODES).float()
        count = selection.sum(0).unsqueeze(1)
        centers = torch.where(count > 0, selection.T @ sample / count.clamp_min(1), centers)
    centers = centers.half()
    return centers, scales, nearest(unit, centers.float())


def fp16(tensor):
    return tensor.detach().numpy().astype("<f2", copy=False).tobytes()


def decode_fp16(raw, shape):
    return torch.from_numpy(np.frombuffer(raw, dtype="<f2").copy()).reshape(shape).float()


def packed(ids):
    a = ids.numpy().astype(np.uint8)
    if len(a) % 2 or int(ids.max()) >= CODES or int(ids.min()) < 0:
        raise ValueError("Four-bit address range")
    return (a[::2] | (a[1::2] << 4)).tobytes()


def unpacked(raw):
    a = np.frombuffer(raw, dtype=np.uint8)
    ids = np.empty(len(a) * 2, dtype=np.int64)
    ids[::2], ids[1::2] = a & 15, a >> 4
    return torch.from_numpy(ids)


class CPUTrainingLinear(torch.autograd.Function):
    """Use the native BF16 forward and explicit FP32 accumulation in backward."""

    @staticmethod
    def forward(ctx, inputs, weight):
        ctx.save_for_backward(inputs, weight)
        return F.linear(inputs, weight)

    @staticmethod
    def backward(ctx, gradient):
        inputs, weight = ctx.saved_tensors
        grad_output = gradient.flatten(0, -2).float()
        input_grad = weight_grad = None
        if ctx.needs_input_grad[0]:
            input_grad = (grad_output @ weight.float()).reshape_as(inputs).to(inputs.dtype)
        if ctx.needs_input_grad[1]:
            weight_grad = (grad_output.T @ inputs.flatten(0, -2).float()).to(weight.dtype)
        return input_grad, weight_grad


def artifact_path(scratch, descriptor):
    target = scratch / descriptor["scratch_relative_path"]
    if not target.resolve().is_relative_to(scratch.resolve()) or target.is_symlink():
        raise ValueError("Artifact outside run scratch")
    return target


def save_artifact(path, raw):
    scratch = scratch_root()
    descriptor = dict(scratch_relative_path=str(path.relative_to(scratch)), bytes=len(raw), sha256=sha(raw))
    guard(extra=len(raw))
    with artifact_path(scratch, descriptor).open("xb") as stream:
        stream.write(raw)
    return descriptor


def read_artifact(scratch, descriptor):
    raw = artifact_path(scratch, descriptor).read_bytes()
    if len(raw) != descriptor["bytes"] or sha(raw) != descriptor["sha256"]:
        raise ValueError("Qwen package digest or size mismatch")
    return raw


class Mount:
    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.layers = tuple(CFG["configurations"][name])
        self.layer_mask = sum(1 << n for n in self.layers)
        self.slices = [slice(int(CFG["row_start_by_layer"][str(n)]),
                             int(CFG["row_start_by_layer"][str(n)]) + ROWS)
                       for n in self.layers for _ in range(PROJS)]
        self.parts = [getattr(model.model.layers[n].mlp, projection)
                      for n in self.layers for projection in CFG["projections"]]
        self.native = torch.stack([p.weight[s].clone() for p, s in zip(self.parts, self.slices, strict=True)])
        self.native_parent = CFG["model_sha256"]["model.safetensors"]
        self.base_sha = None
        self.patch_size = HEADER.size + len(self.parts) * PATCH_BYTES_PER_PROJ

    def frame(self, kind, parent, body):
        return HEADER.pack(b"S20D", 1, KINDS[kind], self.layer_mask, bytes.fromhex(parent)) + body

    def unframe(self, raw, kind, parent, body_size):
        if (len(raw) != HEADER.size + body_size
                or HEADER.unpack_from(raw) != (b"S20D", 1, KINDS[kind], self.layer_mask, bytes.fromhex(parent))):
            raise ValueError("Qwen file metadata, parent or length mismatch")
        return raw[HEADER.size:]

    def encode_base(self):
        parts = []
        for i, layer in enumerate(self.layers):
            bank, scales, ids = fit_bank(self.native[i * PROJS:(i + 1) * PROJS], layer)
            parts.extend((fp16(bank), fp16(scales), packed(ids)))
        return self.frame("vq", self.native_parent, b"".join(parts))

    def decode_base(self, raw):
        body = self.unframe(raw, "vq", self.native_parent, len(self.layers) * VQ_BYTES)
        banks, scales, ids = [], [], []
        b_end, s_end = 2 * CODES * TILE, 2 * (CODES * TILE + PROJS * TILES)
        for off in range(0, len(body), VQ_BYTES):
            layer = body[off:off + VQ_BYTES]
            banks.append(decode_fp16(layer[:b_end], (CODES, TILE)))
            scales.append(decode_fp16(layer[b_end:s_end], (PROJS * TILES, 1)))
            ids.append(unpacked(layer[s_end:]))
        self.banks, self.scales, self.ids = map(torch.stack, (banks, scales, ids))
        self.base_sha = sha(raw)
        self.vq = self.address_weights(self.ids)

    def refreeze_base(self):
        body = b"".join(fp16(bank) + fp16(scale) + packed(ids)
                        for bank, scale, ids in zip(self.banks, self.scales, self.ids, strict=True))
        return self.frame("vq", self.native_parent, body)

    def hard_ids(self, proxy):
        return torch.stack([nearest(row, bank) for row, bank in zip(proxy, self.banks, strict=True)])

    def centers(self, ids):
        return torch.stack([bank[address] for bank, address in zip(self.banks, ids, strict=True)])

    def address_weights(self, ids, proxy=None):
        values = self.centers(ids)
        if proxy is not None:
            values = values + (proxy - proxy.detach())
        return (values * self.scales).reshape_as(self.native).bfloat16()

    def lowrank_weights(self, factors):
        a, b, small_a, small_b = factors
        delta = b @ a + F.pad(small_b @ small_a, (0, COLS - PART))
        return (self.vq.float() + CFG["lowrank"]["scale"] * delta).bfloat16()

    def encode_patch(self, kind, state):
        if kind == "address":
            body = packed(state.reshape(-1))
        elif kind == "lowrank":
            body = b"".join(map(fp16, state))
        else:
            raise ValueError("Unknown Qwen patch kind")
        if len(body) + HEADER.size != self.patch_size:
            raise ValueError("Patch does not reach exact physical byte budget")
        return self.frame(kind, self.base_sha, body)

    def decode_patch(self, kind, raw):
        body = self.unframe(raw, kind, self.base_sha, self.patch_size - HEADER.size)
        if kind == "address":
            state = unpacked(body).reshape_as(self.ids)
            return self.address_weights(state), state
        factors, off = [], 0
        for dims in ((RANK, COLS), (ROWS, RANK), (1, PART), (ROWS, 1)):
            shape = (len(self.parts), *dims)
            end = off + 2 * int(np.prod(shape))
            factors.append(decode_fp16(body[off:end], shape))
            off = end
        if off != len(body):
            raise ValueError("LoRA payload does not contain exactly the declared factors")
        return self.lowrank_weights(factors), factors

    @torch.no_grad()
    def assign(self, values):
        for part, s, value in zip(self.parts, self.slices, values, strict=True):
            part.weight[s].copy_(value)

    def live_slice_sha(self):
        return tensor_sha(torch.stack([p.weight[s] for p, s in zip(self.parts, self.slices, strict=True)]))

    def frozen_digest(self):
        targeted = {id(p.weight): s for p, s in zip(self.parts, self.slices, strict=True)}
        digest = sha256()
        for name, params in self.model.named_parameters():
            digest.update(name.encode())
            if (s := targeted.get(id(params))) is not None:
                for tail in (params[:s.start], params[s.stop:]):
                    digest.update(bytes.fromhex(tensor_sha(tail)))
            else:
                digest.update(bytes.fromhex(tensor_sha(params)))
        return digest.hexdigest()

    def logits(self, tokens):
        return self.model(tokens[:, :-1], use_cache=False).logits

    @contextmanager
    def training_weights(self, weights, *, fast_backward=False):
        linear = CPUTrainingLinear.apply if fast_backward else F.linear

        def forwarding(part, s, rows):
            def forward(inputs):
                return linear(inputs, torch.cat((part.weight[:s.start], rows, part.weight[s.stop:])))
            return forward

        def frozen_forward(part):
            def forward(inputs):
                if inputs.requires_grad:
                    return CPUTrainingLinear.apply(inputs, part.weight)
                return F.linear(inputs, part.weight)
            return forward

        targets = set(self.parts)
        frozen = [p for p in self.model.modules() if isinstance(p, torch.nn.Linear) and p not in targets
                  and p.bias is None] if fast_backward else []
        overrides = [*self.parts, *frozen]
        if any("forward" in part.__dict__ for part in overrides):
            raise RuntimeError("Target projection already overridden")
        for part, s, rows in zip(self.parts, self.slices, weights, strict=True):
            part.forward = forwarding(part, s, rows)
        for part in frozen:
            part.forward = frozen_forward(part)
        try:
            yield
        finally:
            for part in overrides:
                del part.forward


def losses(logits, tokens):
    return F.cross_entropy(logits.float().flatten(0, 1), tokens[:, 1:].flatten(),
                           reduction="none").reshape(tokens.shape[0], -1)
