from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import hashlib
import json
import numpy as np

PRIMITIVES = [
    "permute",
    "select",
    "pairwise_compare",
    "conditional_mix",
    "nonlinear_map",
    "aggregate",
]


@dataclass(frozen=True)
class OpSpec:
    name: str
    params: dict[str, Any]


@dataclass(frozen=True)
class ProgramSpec:
    program_id: str
    ops: list[OpSpec]
    depth: int
    input_dim: int
    output_dim: int
    family: str = "level1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "depth": self.depth,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "family": self.family,
            "ops": [{"name": op.name, "params": op.params} for op in self.ops],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ProgramSpec":
        return ProgramSpec(
            program_id=d["program_id"],
            ops=[OpSpec(o["name"], dict(o["params"])) for o in d["ops"]],
            depth=int(d["depth"]),
            input_dim=int(d["input_dim"]),
            output_dim=int(d["output_dim"]),
            family=d.get("family", "level1"),
        )


def _rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(None if rng is None else int(rng))


def canonical_signature(spec: ProgramSpec) -> str:
    parts = [f"D{spec.depth};I{spec.input_dim};O{spec.output_dim}"]
    for op in spec.ops:
        items = sorted((k, _jsonable(v)) for k, v in op.params.items())
        p = ",".join(f"{k}={json.dumps(v, sort_keys=True)}" for k, v in items)
        parts.append(f"{op.name}({p})")
    return "|".join(parts)


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


def sample_program(
    rng: np.random.Generator | int | None,
    *,
    depth: int,
    input_dim: int = 8,
    output_dim: int = 2,
    program_id: str = "",
    allowed_primitives: list[str] | None = None,
) -> ProgramSpec:
    rng = _rng(rng)
    allowed = list(PRIMITIVES if allowed_primitives is None else allowed_primitives)
    ops: list[OpSpec] = []
    dim = input_dim
    for _ in range(depth):
        name = str(rng.choice(allowed))
        if name == "permute":
            perm = rng.permutation(dim).astype(int).tolist()
            ops.append(OpSpec(name, {"perm": [int(x) for x in perm]}))
        elif name == "select":
            k = int(rng.integers(max(2, output_dim), dim + 1))
            idx = rng.choice(dim, size=k, replace=False).astype(int).tolist()
            ops.append(OpSpec(name, {"indices": [int(x) for x in idx]}))
            dim = k
        elif name == "pairwise_compare":
            a = int(rng.integers(0, dim))
            b = int(rng.integers(0, dim - 1))
            if b >= a:
                b += 1
            ops.append(OpSpec(name, {"a": a, "b": b, "mode": str(rng.choice(["gt", "lt"]))}))
            dim = dim + 1
        elif name == "conditional_mix":
            cond = int(rng.integers(0, dim))
            width = int(rng.integers(1, max(2, min(dim, 4) + 1)))
            src = rng.choice(dim, size=width, replace=width > dim).astype(int).tolist()
            alt = rng.choice(dim, size=width, replace=width > dim).astype(int).tolist()
            alpha = float(rng.uniform(0.1, 0.9))
            ops.append(OpSpec(name, {"cond": cond, "src": [int(x) for x in src], "alt": [int(x) for x in alt], "alpha": alpha}))
        elif name == "nonlinear_map":
            w = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
            bias = float(rng.normal(0.0, 0.5))
            kind = str(rng.choice(["tanh", "sin", "relu2"]))
            ops.append(OpSpec(name, {"weights": [float(x) for x in w], "bias": bias, "kind": kind}))
        elif name == "aggregate":
            k = int(rng.integers(output_dim, min(dim, output_dim + 3) + 1))
            groups = []
            for _g in range(k):
                gsize = int(rng.integers(1, min(4, dim) + 1))
                idx = rng.choice(dim, size=gsize, replace=False).astype(int).tolist()
                weights = rng.normal(0.0, 1.0, size=(gsize,)).astype(np.float32).tolist()
                groups.append({"indices": [int(x) for x in idx], "weights": [float(x) for x in weights]})
            ops.append(OpSpec(name, {"groups": groups}))
            dim = k
        else:
            raise ValueError(name)
    proj_idx = rng.choice(dim, size=output_dim, replace=dim < output_dim).astype(int).tolist()
    proj_w = rng.normal(0.0, 1.0, size=(output_dim,)).astype(np.float32).tolist()
    ops.append(OpSpec("final_linear", {"indices": [int(x) for x in proj_idx], "weights": [float(x) for x in proj_w]}))
    return ProgramSpec(
        program_id=program_id or "prog",
        ops=ops,
        depth=depth,
        input_dim=input_dim,
        output_dim=output_dim,
    )


class ProgramInterpreter:
    def execute(self, spec: ProgramSpec, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != spec.input_dim:
            raise ValueError(f"expected input_dim {spec.input_dim}, got {x.shape[1]}")
        h = x
        for op in spec.ops:
            h = self._apply(op, h)
        h = np.asarray(h, dtype=np.float32)
        if h.shape[1] != spec.output_dim:
            if h.shape[1] > spec.output_dim:
                h = h[:, : spec.output_dim]
            else:
                pad = np.zeros((h.shape[0], spec.output_dim - h.shape[1]), dtype=np.float32)
                h = np.concatenate([h, pad], axis=1)
        return h.astype(np.float32)

    def _apply(self, op: OpSpec, h: np.ndarray) -> np.ndarray:
        p = op.params
        n, d = h.shape
        if op.name == "permute":
            perm = np.asarray(p["perm"], dtype=int) % max(d, 1)
            if len(perm) != d:
                perm = np.arange(d)
            return h[:, perm]
        if op.name == "select":
            idx = np.asarray(p["indices"], dtype=int) % d
            return h[:, idx]
        if op.name == "pairwise_compare":
            a = int(p["a"]) % d
            b = int(p["b"]) % d
            if a == b:
                b = (b + 1) % d
            mode = p.get("mode", "gt")
            if mode == "lt":
                cmp = (h[:, a] < h[:, b]).astype(np.float32)
            else:
                cmp = (h[:, a] > h[:, b]).astype(np.float32)
            return np.concatenate([h, cmp[:, None]], axis=1)
        if op.name == "conditional_mix":
            cond = int(p["cond"]) % d
            src = np.asarray(p["src"], dtype=int) % d
            alt = np.asarray(p["alt"], dtype=int) % d
            alpha = float(p["alpha"])
            mask = (h[:, cond : cond + 1] > 0).astype(np.float32)
            mixed = alpha * h[:, src] + (1.0 - alpha) * h[:, alt]
            out = h.copy()
            out[:, src] = mask * mixed + (1.0 - mask) * out[:, src]
            return out
        if op.name == "nonlinear_map":
            w = np.asarray(p["weights"], dtype=np.float32)
            if w.shape[0] != d:
                w = np.resize(w, (d,)).astype(np.float32)
            bias = float(p.get("bias", 0.0))
            kind = p.get("kind", "tanh")
            z = (h * w[None, :]).sum(axis=1, keepdims=True) + bias
            if kind == "sin":
                nz = np.sin(z)
            elif kind == "relu2":
                nz = np.maximum(z, 0.0) ** 2
            else:
                nz = np.tanh(z)
            return h + nz
        if op.name == "aggregate":
            groups = p["groups"]
            feats = []
            for g in groups:
                idx = np.asarray(g["indices"], dtype=int) % d
                w = np.asarray(g["weights"], dtype=np.float32)
                if w.shape[0] != len(idx):
                    w = np.resize(w, (len(idx),)).astype(np.float32)
                feats.append((h[:, idx] * w[None, :]).sum(axis=1))
            return np.stack(feats, axis=1).astype(np.float32)
        if op.name == "final_linear":
            idx = np.asarray(p["indices"], dtype=int) % d
            w = np.asarray(p["weights"], dtype=np.float32)
            if w.shape[0] != len(idx):
                w = np.resize(w, (len(idx),)).astype(np.float32)
            return (h[:, idx] * w[None, :]).astype(np.float32)
        raise ValueError(f"unknown op {op.name}")


def semantic_signature(spec: ProgramSpec, probe_inputs: np.ndarray) -> str:
    interp = ProgramInterpreter()
    y = interp.execute(spec, probe_inputs)
    y = np.round(y, 4)
    h = hashlib.sha1(y.tobytes()).hexdigest()
    return h
