from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator
import hashlib
import numpy as np

from .programs import ProgramSpec, ProgramInterpreter
from .splits import SplitManifest


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)


@dataclass
class Episode:
    task_id: str
    placement_id: str
    cell: str
    support_x: np.ndarray
    support_y: np.ndarray
    query_x: np.ndarray
    query_y: np.ndarray
    calibration_x: np.ndarray
    calibration_y: np.ndarray
    target_scale: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "placement_id": self.placement_id,
            "cell": self.cell,
            "target_scale": self.target_scale,
            "metadata": self.metadata,
        }


class EpisodeSampler:
    """Deterministic paired-episode sampler.

    Independent RNG streams are derived from (global_seed, stream_name, task_id, placement_id, index).
    This makes episodes reproducible and allows paired evaluation across methods.
    """

    def __init__(self, manifest: SplitManifest, *, seed: int | None = None, input_noise: float = 0.0):
        self.manifest = manifest
        self.seed = int(self.manifest.seed if seed is None else seed)
        self.input_noise = float(input_noise)
        self.interpreter = ProgramInterpreter()
        self._program_cache: dict[str, ProgramSpec] = {}

    def get_program(self, task_id: str) -> ProgramSpec:
        if task_id not in self._program_cache:
            self._program_cache[task_id] = ProgramSpec.from_dict(self.manifest.programs[task_id])
        return self._program_cache[task_id]

    def _stream_rng(self, stream: str, task_id: str, placement_id: str, index: int) -> np.random.Generator:
        base = _stable_int(f"{self.seed}|{stream}|{task_id}|{placement_id}|{index}")
        # mix in global seed for domain separation
        return _rng((base ^ (self.seed * 0x9E3779B185EB6C2D)) & 0xFFFFFFFFFFFFFFFF)

    def _sample_inputs(self, rng: np.random.Generator, n: int, input_dim: int) -> np.ndarray:
        x = rng.normal(0.0, 1.0, size=(n, input_dim)).astype(np.float32)
        if self.input_noise > 0:
            x = x + rng.normal(0.0, self.input_noise, size=x.shape).astype(np.float32)
        return x

    def _eval(self, spec: ProgramSpec, x: np.ndarray) -> np.ndarray:
        return self.interpreter.execute(spec, x).astype(np.float32)

    def target_scale(self, task_id: str) -> float:
        # Calibration scale estimated from an independent stream; not used for adaptation.
        spec = self.get_program(task_id)
        rng = self._stream_rng("calibration", task_id, "__scale__", 0)
        cal_n = int(self.manifest.task_meta.get("calibration_size", 256))
        x = self._sample_inputs(rng, cal_n, spec.input_dim)
        y = self._eval(spec, x)
        var = float(np.var(y))
        return max(var, 1e-3)

    def sample_episode(self, *, cell: str, task_id: str, placement_id: str, support_size: int | None = None, index: int = 0) -> Episode:
        spec = self.get_program(task_id)
        support_n = int(self.manifest.task_meta.get("primary_support", 32) if support_size is None else support_size)
        query_n = int(self.manifest.task_meta.get("query_size", 256))
        cal_n = int(self.manifest.task_meta.get("calibration_size", 256))
        sup_x = self._sample_inputs(self._stream_rng("support", task_id, placement_id, index), support_n, spec.input_dim)
        qry_x = self._sample_inputs(self._stream_rng("query", task_id, placement_id, index), query_n, spec.input_dim)
        cal_x = self._sample_inputs(self._stream_rng("calibration", task_id, placement_id, index), cal_n, spec.input_dim)
        sup_y = self._eval(spec, sup_x)
        qry_y = self._eval(spec, qry_x)
        cal_y = self._eval(spec, cal_x)
        scale = float(max(np.var(cal_y), 1e-3))
        return Episode(
            task_id=task_id,
            placement_id=placement_id,
            cell=cell,
            support_x=sup_x,
            support_y=sup_y,
            query_x=qry_x,
            query_y=qry_y,
            calibration_x=cal_x,
            calibration_y=cal_y,
            target_scale=scale,
            metadata={
                "support_size": support_n,
                "query_size": query_n,
                "calibration_size": cal_n,
                "index": int(index),
                "seed": self.seed,
                "streams": ["support", "query", "calibration"],
            },
        )

    def iter_cell(self, cell: str, *, support_size: int | None = None, indices: list[int] | None = None) -> Iterator[Episode]:
        cell_def = self.manifest.cells[cell]
        idxs = [0] if indices is None else list(indices)
        for task_id in cell_def["programs"]:
            for placement_id in cell_def["placements"]:
                for idx in idxs:
                    yield self.sample_episode(cell=cell, task_id=task_id, placement_id=placement_id, support_size=support_size, index=idx)

    def paired_design(self, cell: str, *, support_size: int | None = None, index: int = 0) -> list[dict[str, Any]]:
        # Identical design IDs across methods/train seeds.
        out = []
        for ep in self.iter_cell(cell, support_size=support_size, indices=[index]):
            out.append({"cell": cell, "task_id": ep.task_id, "placement_id": ep.placement_id, "index": index, "support_size": ep.metadata["support_size"]})
        return out
