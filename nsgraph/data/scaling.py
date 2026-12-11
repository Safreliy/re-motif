"""Deterministic supervised and contextual-bandit data for the scaling run."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch
from torch import Tensor

_PROFILES = {
    "baseline": {"sft": 40_960, "rl": 4_096, "eval": 1_024},
    "scaled": {"sft": 131_072, "rl": 32_768, "eval": 4_096},
}
_TASK_COUNTS = {"baseline": 8, "scaled": 32}
_SPLIT_STREAM = {"sft": 1, "rl": 2, "eval": 3}


@dataclass(frozen=True)
class RegressionBatch:
    x: Tensor
    y: Tensor
    task_id: int

    def reward(self, actions: Tensor) -> Tensor:
        """Return one negative squared-error reward per continuous action."""
        if actions.shape != self.y.shape:
            raise ValueError(f"expected actions shaped {tuple(self.y.shape)}, got {tuple(actions.shape)}")
        return -(actions - self.y.to(actions)).square().mean(dim=-1)


class RegressionDataset:
    """Known teacher tasks with independent SFT, RL and evaluation inputs.

    Each task composes two nonlinear features from a common teacher basis.
    Evaluation uses held-out inputs on the same tasks. RL uses fresh contexts
    with an oracle that scores actions. The trainer receives no logged actions
    or rewards from an earlier policy.
    """

    def __init__(
        self, profile: str, *, seed: int, input_dim: int = 6, train_multiplier: int = 1
    ):
        if profile not in _PROFILES:
            raise ValueError(f"unknown data profile {profile!r}")
        if seed < 0 or input_dim < 1:
            raise ValueError("seed must be nonnegative and input_dim must be positive")
        if train_multiplier < 1:
            raise ValueError("train multiplier must be positive")
        self.profile = profile
        self.train_multiplier = train_multiplier
        self.seed = seed
        self.input_dim = input_dim
        self.task_count = _TASK_COUNTS[profile]
        basis_count = self.task_count // 2
        teacher = np.random.default_rng([seed, 0])
        coefficients = teacher.standard_normal((basis_count, input_dim + 1), dtype=np.float32)
        self.directions = coefficients[:, :input_dim] / np.sqrt(np.float32(input_dim))
        self.biases = coefficients[:, -1] * np.float32(0.4)
        self._splits: dict[str, tuple[tuple[Tensor, Tensor], ...]] = {}

    def _generate(self, split: str) -> tuple[tuple[Tensor, Tensor], ...]:
        rows_per_task = _PROFILES[self.profile][split] // self.task_count
        if split != "eval":
            rows_per_task *= self.train_multiplier
        stream = _SPLIT_STREAM[split]
        basis_count = len(self.biases)
        tasks = []
        for task_id in range(self.task_count):
            rng = np.random.default_rng([self.seed, stream, task_id])
            x = rng.standard_normal((rows_per_task, self.input_dim), dtype=np.float32)
            baseline_tasks = _TASK_COUNTS["baseline"]
            if task_id < baseline_tasks:
                baseline_basis = baseline_tasks // 2
                first, offset = task_id % baseline_basis, 1 + task_id // baseline_basis
                second = (first + offset) % baseline_basis
            else:
                extra_task = task_id - baseline_tasks
                first, offset = extra_task % basis_count, 3 + extra_task // basis_count
                second = (first + offset) % basis_count
            indices = [first, second]
            a, b = np.tanh(x @ self.directions[indices].T + self.biases[indices]).T
            y = (a + np.float32(0.6) * b + np.float32(0.3) * a * b)[:, None]
            tasks.append((torch.from_numpy(x), torch.from_numpy(y)))
        return tuple(tasks)

    def _tasks(self, split: str) -> tuple[tuple[Tensor, Tensor], ...]:
        if split not in self._splits:
            self._splits[split] = self._generate(split)
        return self._splits[split]

    def iter_batches(self, split: str, batch_size: int, *, epoch: int = 0) -> Iterator[RegressionBatch]:
        """Yield each example once per epoch in reproducible, single-task batches."""
        if batch_size < 1 or epoch < 0:
            raise ValueError("batch_size must be positive and epoch must be nonnegative")
        tasks = self._tasks(split)
        rng = np.random.default_rng([self.seed, _SPLIT_STREAM[split], epoch, 1])
        orders = [rng.permutation(len(x)) for x, _ in tasks]
        batches = [
            (task_id, start)
            for task_id, order in enumerate(orders)
            for start in range(0, len(order), batch_size)
        ]
        for batch_id in rng.permutation(len(batches)):
            task_id, start = batches[batch_id]
            indices = orders[task_id][start:start + batch_size]
            x, y = tasks[task_id]
            yield RegressionBatch(x[indices], y[indices], task_id)

    def summary(self) -> dict:
        """Count generated rows and fingerprint features and teacher targets."""
        splits = {}
        for split in _SPLIT_STREAM:
            digest = hashlib.sha256()
            rows = 0
            for x, y in self._tasks(split):
                rows += len(x)
                digest.update(x.numpy().tobytes())
                digest.update(y.numpy().tobytes())
            splits[split] = {"examples": rows, "sha256": digest.hexdigest()}
        return {
            "profile": self.profile,
            "seed": self.seed,
            "input_dim": self.input_dim,
            "teacher_tasks": self.task_count,
            "splits": splits,
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify generated scaling data and report split sizes.")
    parser.add_argument("profile", choices=_PROFILES)
    parser.add_argument("--seed", type=int, default=601)
    args = parser.parse_args()
    dataset = RegressionDataset(args.profile, seed=args.seed)
    seen = set()
    summary = dataset.summary()
    for split, info in summary["splits"].items():
        count = 0
        for batch in dataset.iter_batches(split, 64):
            if not torch.isfinite(batch.x).all() or not torch.isfinite(batch.y).all():
                raise ValueError(f"non-finite example in {split}")
            for row in batch.x.numpy():
                key = row.tobytes()
                if key in seen:
                    raise ValueError(f"repeated input in {split}")
                seen.add(key)
            count += len(batch.x)
        if count != info["examples"]:
            raise ValueError(f"loader yielded {count} rows for {split}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
