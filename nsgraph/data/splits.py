from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import hashlib
import json
import numpy as np

from .programs import ProgramSpec, sample_program, canonical_signature, semantic_signature


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _hash_obj(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode()).hexdigest()


@dataclass
class SplitManifest:
    version: str
    seed: int
    config: dict[str, Any]
    programs: dict[str, dict[str, Any]]
    program_splits: dict[str, list[str]]  # train/validation/test/ood_depth
    placement_splits: dict[str, list[str]] # known/new
    cells: dict[str, dict[str, list[str]]] # cell -> {programs, placements}
    task_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "seed": self.seed,
            "config": self.config,
            "programs": self.programs,
            "program_splits": self.program_splits,
            "placement_splits": self.placement_splits,
            "cells": self.cells,
            "task_meta": self.task_meta,
            "manifest_hash": _hash_obj({
                "version": self.version,
                "seed": self.seed,
                "config": self.config,
                "program_splits": self.program_splits,
                "placement_splits": self.placement_splits,
                "cells": self.cells,
                "program_ids": sorted(self.programs.keys()),
            }),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SplitManifest":
        return SplitManifest(
            version=d["version"],
            seed=int(d["seed"]),
            config=dict(d["config"]),
            programs=dict(d["programs"]),
            program_splits={k: list(v) for k, v in d["program_splits"].items()},
            placement_splits={k: list(v) for k, v in d["placement_splits"].items()},
            cells={k: {kk: list(vv) for kk, vv in v.items()} for k, v in d["cells"].items()},
            task_meta=dict(d.get("task_meta", {})),
        )

    def program_ids(self, split: str) -> list[str]:
        return list(self.program_splits[split])

    def placement_ids(self, split: str) -> list[str]:
        return list(self.placement_splits[split])


def _generate_program_pool(rng: np.random.Generator, *, n: int, depths: list[int], input_dim: int, output_dim: int, prefix: str) -> list[ProgramSpec]:
    out: list[ProgramSpec] = []
    seen_struct: set[str] = set()
    for i in range(n * 3):
        depth = int(rng.choice(depths))
        spec = sample_program(rng, depth=depth, input_dim=input_dim, output_dim=output_dim, program_id=f"{prefix}_{len(out):04d}")
        sig = canonical_signature(spec)
        if sig in seen_struct:
            continue
        seen_struct.add(sig)
        out.append(spec)
        if len(out) >= n:
            break
    if len(out) < n:
        raise RuntimeError(f"could only generate {len(out)}/{n} unique programs")
    return out


def _semantic_dedupe(specs: list[ProgramSpec], *, probe_seed: int, n_probe: int = 256) -> list[ProgramSpec]:
    rng = _rng(probe_seed)
    # fixed probe distribution
    probes = rng.normal(0.0, 1.0, size=(n_probe, specs[0].input_dim)).astype(np.float32)
    seen = set()
    out = []
    for s in specs:
        sig = semantic_signature(s, probes)
        if sig in seen:
            continue
        seen.add(sig)
        out.append(s)
    return out


def build_level1_split_manifest(config: dict[str, Any]) -> SplitManifest:
    seed = int(config.get("seed", 0))
    version = str(config.get("version", "level1-v1"))
    input_dim = int(config.get("input_dim", 8))
    output_dim = int(config.get("output_dim", 2))
    n_train = int(config.get("n_train", 256))
    n_val = int(config.get("n_val", 64))
    n_test = int(config.get("n_test", 128))
    n_ood = int(config.get("n_ood_depth", 64))
    train_depths = list(config.get("train_depths", [3, 4, 5, 6]))
    ood_depths = list(config.get("ood_depths", [7, 8, 9, 10]))
    rng = _rng(seed)

    # overgenerate then semantic-dedupe
    pool = _generate_program_pool(rng, n=n_train + n_val + n_test + 32, depths=train_depths, input_dim=input_dim, output_dim=output_dim, prefix="p")
    pool = _semantic_dedupe(pool, probe_seed=seed + 17)
    if len(pool) < n_train + n_val + n_test:
        # top up
        extra = _generate_program_pool(_rng(seed + 99), n=(n_train + n_val + n_test - len(pool) + 32), depths=train_depths, input_dim=input_dim, output_dim=output_dim, prefix="p2")
        pool = _semantic_dedupe(pool + extra, probe_seed=seed + 23)
    if len(pool) < n_train + n_val + n_test:
        raise RuntimeError(f"insufficient semantically-unique programs: {len(pool)}")
    # deterministic split
    perm = rng.permutation(len(pool)).tolist()
    pool = [pool[i] for i in perm]
    train = pool[:n_train]
    val = pool[n_train:n_train + n_val]
    test = pool[n_train + n_val:n_train + n_val + n_test]

    ood = _generate_program_pool(_rng(seed + 7), n=n_ood + 16, depths=ood_depths, input_dim=input_dim, output_dim=output_dim, prefix="ood")
    # semantic dedupe against all existing
    probes = _rng(seed + 31).normal(0.0, 1.0, size=(256, input_dim)).astype(np.float32)
    seen = {semantic_signature(s, probes) for s in (train + val + test)}
    ood_keep = []
    for s in ood:
        sig = semantic_signature(s, probes)
        if sig in seen:
            continue
        seen.add(sig)
        ood_keep.append(s)
        if len(ood_keep) >= n_ood:
            break
    if len(ood_keep) < n_ood:
        raise RuntimeError("insufficient OOD-depth programs after semantic dedupe")

    programs: dict[str, dict[str, Any]] = {}
    for s in train + val + test + ood_keep:
        programs[s.program_id] = s.to_dict()

    # placements are fixed names; actual graph manifests emitted separately
    known = ["grid_2x4_q3_s0", "staggered_2x4_q3", "chain_4_q3"]
    new = ["grid_2x4_q3_s1", "sparse_2x4_q3"]
    cells = {
        "control_in_dist": {"programs": [s.program_id for s in train], "placements": known},
        "comp_new_program_known_placement": {"programs": [s.program_id for s in test], "placements": known},
        "new_placement_known_program": {"programs": [s.program_id for s in val], "placements": new},
        "joint_new_program_new_placement": {"programs": [s.program_id for s in test], "placements": new},
        "ood_depth_new_placement": {"programs": [s.program_id for s in ood_keep], "placements": new},
    }

    task_meta = {
        "primary_h1_cell": "joint_new_program_new_placement",
        "support_sizes": [8, 32, 128],
        "primary_support": 32,
        "query_size": int(config.get("query_size", 256)),
        "calibration_size": int(config.get("calibration_size", 256)),
        "eval_steps": [0, 1, 5, 10, 20],
        "metric": "normalized_mse_auc_log1p_steps",
    }
    return SplitManifest(
        version=version,
        seed=seed,
        config=config,
        programs=programs,
        program_splits={
            "train": [s.program_id for s in train],
            "validation": [s.program_id for s in val],
            "test": [s.program_id for s in test],
            "ood_depth_test": [s.program_id for s in ood_keep],
        },
        placement_splits={"known": known, "new": new},
        cells=cells,
        task_meta=task_meta,
    )


def save_manifest(manifest: SplitManifest, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2, ensure_ascii=False)


def load_manifest(path: str) -> SplitManifest:
    with open(path, encoding="utf-8") as f:
        return SplitManifest.from_dict(json.load(f))
