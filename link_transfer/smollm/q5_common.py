"""CPU-only subset of the Q5 loader used by the open SmolLM2 pilot."""
import hashlib
import json
import math
import re
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

_MODEL = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
_CONFIG = "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"
FIT_FILES = {
    'fit.ids': '0c0a02b3558e7d47d14371d6989c99637f8e8e7c6a0d3131bbeff33744384079',
    'smol-fit.i32': 'f2e93cdb3a75cf7aeca3ec1ece1cdc66de82f4038369685eaf7dad4f52bb7dcd',
}
_FAMILIES = ("gate", "up", "down")
_OPEN = {"fit": 2048}
Decoded = dict[str, Tensor | Callable[[Tensor], Tensor]]
Capture = Callable[[str, Tensor], None]


def configure(seed: int) -> None:
    if sys.byteorder != "little" or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Требуется little-endian и целое неотрицательное зерно")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("TF32 остался активным")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw(value: Tensor) -> bytes:
    return value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


def _read(path: Path, sha: str, size: int | None = None) -> bytes:
    if path.is_symlink() or (size is not None and path.stat().st_size != size):
        raise ValueError("Неожиданный путь или размер")
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError(f"Неверный SHA-256 файла {path.name}")
    return data


def _phase(split: str, allowed: tuple[str, ...]) -> None:
    if not allowed or any(s not in _OPEN for s in allowed) or split not in allowed or split not in _OPEN:
        raise ValueError("Панель закрыта")


def open_panel(inputs: str | Path, split: str, *, allowed: tuple[str, ...]) -> tuple[Tensor, list[str]]:
    """Проверяет допуск до обращения к каталогу. Хеши статей остаются только в памяти."""
    _phase(split, allowed)
    root = Path(inputs)
    if root.is_symlink():
        raise ValueError("Подмена каталога")
    n = _OPEN[split]

    def checked(name: str) -> bytes:
        return _read(root / name, FIT_FILES[name], n*(65 if name.endswith(".ids") else 513*4))

    ids = checked(f"{split}.ids").decode("ascii").splitlines()
    if len(set(ids)) != n or len(ids) != n or not all(re.fullmatch("[0-9a-f]{64}", x) for x in ids):
        raise ValueError("Неверный список статей")
    words = np.frombuffer(checked(f"smol-{split}.i32"), dtype="<i4").reshape(n, 513)
    if words.min() < 0 or words.max() >= 49_152:
        raise ValueError("Токен вне словаря")
    return torch.from_numpy(words.astype(np.int64)), ids


def inventory(cfg: dict) -> dict[str, tuple[int, ...]]:
    h, i = cfg["hidden_size"], cfg["intermediate_size"]
    kv = h * cfg["num_key_value_heads"] // cfg["num_attention_heads"]
    shapes = {"model.embed_tokens.weight": (cfg["vocab_size"], h), "model.norm.weight": (h,)}
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + name + ".weight"] = (h,)
        for name in "qkvo":
            shapes[prefix + f"self_attn.{name}_proj.weight"] = (kv if name in "kv" else h, h)
        for name in _FAMILIES:
            shapes[prefix + f"mlp.{name}_proj.weight"] = (h, i) if name == "down" else (i, h)
    return shapes


def _load(path: Path, cfg: dict) -> dict[str, Tensor]:
    if path.is_symlink():
        raise ValueError("Ссылка на модель")
    tensors = {}
    with path.open("rb") as f:
        sha = hashlib.sha256()
        while block := f.read(2**20):
            sha.update(block)
        if sha.hexdigest() != _MODEL:
            raise ValueError("Не совпал SHA-256 модели")
        f.seek(0)
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        shapes = inventory(cfg)
        if header.keys() != shapes.keys():
            raise ValueError("Неожиданный состав модели")
        for name, meta in header.items():
            start, end = meta["data_offsets"]
            if (
                tuple(meta["shape"]) != shapes[name]
                or meta["dtype"] != "BF16"
                or end - start != 2 * math.prod(shapes[name])
            ):
                raise ValueError("Неожиданный тип или размер")
            f.seek(8 + size + start)
            value = torch.frombuffer(bytearray(f.read(end - start)), dtype=torch.bfloat16)
            tensors[name] = value.reshape(shapes[name]).float()
    return tensors


def _name(site: str) -> str:
    layer, kind = site.split(".")
    return f"model.layers.{layer}.mlp.{kind}_proj.weight"


def _all_sites(cfg: dict) -> tuple[str, ...]:
    return tuple(f"{i}.{kind}" for i in range(cfg["num_hidden_layers"]) for kind in _FAMILIES)


class Context:
    def __init__(self, cfg: dict, native: dict[str, Tensor], panels: dict[str, Tensor], hashes: dict) -> None:
        if not cfg["tie_word_embeddings"] or native.keys() != inventory(cfg).keys():
            raise ValueError("Требуются связанные веса и полный состав модели")
        self.cfg, self.native, self.hashes = cfg, native, hashes
        self.device = native["model.norm.weight"].device
        for key, shape in inventory(cfg).items():
            w = native[key]
            if w.shape != shape or w.requires_grad or w.device != self.device or w.dtype != torch.float32:
                raise ValueError("Нарушена схема учителя")
        self._rows = {s: rows.to(self.device) for s, rows in panels.items()}
        self.ids = {s: list(range(len(rows))) for s, rows in panels.items()}
        self.sites = _all_sites(cfg)
        self.w = {s: native[_name(s)] for s in self.sites}
        self.heads, self.kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.dim = cfg["hidden_size"] // self.heads
        pos = torch.arange(512, device=self.device)
        angle = pos[:, None] * cfg["rope_theta"] ** (-torch.arange(0, self.dim, 2, device=self.device) / self.dim)
        self.cos, self.sin = angle.cos().repeat(1, 2), angle.sin().repeat(1, 2)

    def sample(self, split: str, count: int, seed: int, start: int = 0) -> tuple[Tensor, list[int]]:
        _phase(split, tuple(self._rows))
        rows = self._rows[split]
        if not 0 <= start < start + count <= len(rows):
            raise ValueError("Выборка вне панели")
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[start : start + count]
        return rows.index_select(0, order.to(self.device)), order.tolist()

    def _norm(self, x: Tensor, weight: Tensor) -> Tensor:
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg["rms_norm_eps"])) * weight

    def _rope(self, x: Tensor) -> Tensor:
        a, b = x.chunk(2, dim=-1)
        n = x.shape[-2]
        return x * self.cos[:n] + torch.cat((-b, a), dim=-1) * self.sin[:n]

    def ffn(self, layer: int, x: Tensor, decoded: Decoded, capture: Capture | None = None) -> Tensor:
        def project(key: str, z: Tensor) -> Tensor:
            site = f"{layer}.{key}"
            if capture is not None:
                capture(site, z)
            value = decoded.get(site, self.w[site])
            result = value(z) if callable(value) else F.linear(z, value)
            if result.shape != (*z.shape[:-1], self.w[site].size(0)) or result.dtype != x.dtype:
                raise ValueError("Несовместимый результат проекции")
            return result

        return project("down", F.silu(project("gate", x)) * project("up", x))

    def hidden(
        self,
        tokens: Tensor,
        decoded: Decoded,
        capture: Capture | None = None,
        residual: Callable[[int, Tensor], None] | None = None,
    ) -> Tensor:
        b, n = tokens.shape
        if not 0 < n <= 512 or not b or tokens.dtype != torch.long or decoded.keys() - self.w.keys():
            raise ValueError("Неверные входы модели")
        x = F.embedding(tokens, self.native["model.embed_tokens.weight"])
        for layer in range(self.cfg["num_hidden_layers"]):
            prefix = f"model.layers.{layer}."
            z = self._norm(x, self.native[prefix + "input_layernorm.weight"])
            q, k, v = (
                F.linear(z, self.native[prefix + f"self_attn.{key}_proj.weight"])
                .view(b, n, -1, self.dim)
                .transpose(1, 2)
                for key in "qkv"
            )
            repeats = self.heads // self.kv
            attn = F.scaled_dot_product_attention(
                self._rope(q),
                self._rope(k).repeat_interleave(repeats, 1),
                v.repeat_interleave(repeats, 1),
                is_causal=True,
            )
            x = x + F.linear(attn.transpose(1, 2).reshape(b, n, -1), self.native[prefix + "self_attn.o_proj.weight"])
            z = self._norm(x, self.native[prefix + "post_attention_layernorm.weight"])
            if residual is not None:
                residual(layer, x)
            x = x + self.ffn(layer, z, decoded, capture)
        return self._norm(x, self.native["model.norm.weight"])

def load_context(
    *,
    model: str | Path,
    config: str | Path,
    inputs: str | Path,
    seed: int,
    allowed: tuple[str, ...] = ("fit",),
) -> Context:
    _phase("fit", allowed)
    if len(set(allowed)) != len(allowed):
        raise ValueError("Повтор панели")
    configure(seed)
    if Path(config).name != "config.json" or Path(model).name != "model.safetensors":
        raise ValueError("Неверные имена входных файлов")
    cfg = json.loads(_read(Path(config), _CONFIG))
    seen, panels = set(), {}
    for split in allowed:
        panels[split], ids = open_panel(inputs, split, allowed=allowed)
        if seen.intersection(ids):
            raise ValueError("Пересечение статей")
        seen.update(ids)
    return Context(cfg, _load(Path(model), cfg), panels, {"model": _MODEL, "config": _CONFIG, **FIT_FILES})
