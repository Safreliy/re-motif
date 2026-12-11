"""Boundary-only SGD and shared joint and meta-training objectives."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import mse_loss
from torch.optim import Optimizer

Boundary = dict[str, Tensor]
Mode = Literal["joint", "full", "first_order"]


@dataclass(frozen=True)
class Episode:
    support_x: Tensor
    support_y: Tensor
    query_x: Tensor
    query_y: Tensor
    placement: Any


def freeze_external(model: nn.Module) -> None:
    """Freeze the jointly trained synthetic encoder and head before meta-training."""
    for module in (model.encoder, model.head):
        module.requires_grad_(False)
        for parameter in module.parameters():
            parameter.grad = None


def _support_step(
    model: nn.Module,
    episode: Episode,
    boundary: Boundary,
    lr: float,
    *,
    create_graph: bool,
) -> Boundary:
    with torch.enable_grad():
        prediction = model(episode.support_x, episode.placement, boundary)
        gradients = torch.autograd.grad(
            mse_loss(prediction, episode.support_y),
            tuple(boundary.values()),
            create_graph=create_graph,
            allow_unused=True,
        )
        return {
            name: value if gradient is None else value - lr * gradient
            for (name, value), gradient in zip(boundary.items(), gradients, strict=True)
        }


def adapt_boundary(
    model: nn.Module,
    episode: Episode,
    *,
    steps: int = 5,
    lr: float,
    mode: Literal["full", "first_order"] = "full",
) -> Boundary:
    """Return episode-local boundaries linked to the learned phase prior."""
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if mode not in {"full", "first_order"}:
        raise ValueError(f"Unknown inner loop mode: {mode}")
    initial = model.initial_boundary(episode.placement)
    boundary = initial
    for _ in range(steps):
        if mode == "first_order":
            # Each step needs local derivatives, but the query uses only the prior Jacobian.
            boundary = {name: value.detach().requires_grad_() for name, value in boundary.items()}
        boundary = _support_step(model, episode, boundary, lr, create_graph=mode == "full")
    if mode == "first_order" and steps:
        return {
            name: value.detach() + (initial[name] - initial[name].detach())
            for name, value in boundary.items()
        }
    return boundary


def episode_loss(
    model: nn.Module,
    episode: Episode,
    *,
    steps: int = 5,
    lr: float,
    mode: Mode = "full",
) -> Tensor:
    """Return the query loss. Joint training uses the unadapted phase prior."""
    if mode == "joint":
        boundary = model.initial_boundary(episode.placement)
    else:
        boundary = adapt_boundary(model, episode, steps=steps, lr=lr, mode=mode)
    return mse_loss(model(episode.query_x, episode.placement, boundary), episode.query_y)


def train_step(
    model: nn.Module,
    optimizer: Optimizer,
    episodes: Iterable[Episode],
    *,
    steps: int = 5,
    lr: float,
    mode: Mode = "full",
) -> float:
    """Take one outer optimizer step on the mean query loss over episodes."""
    batch = tuple(episodes)
    if not batch:
        raise ValueError("train_step requires at least one episode")
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for episode in batch:
        loss = episode_loss(model, episode, steps=steps, lr=lr, mode=mode)
        (loss / len(batch)).backward()
        losses.append(loss.detach())
    optimizer.step()
    return torch.stack(losses).mean().item()


def evaluate_episode(
    model: nn.Module,
    episode: Episode,
    checkpoints: Iterable[int] = (0, 1, 5, 10, 20),
    *,
    lr: float,
) -> dict[int, float]:
    """Measure raw query MSE along one SGD trajectory without retaining an unroll."""
    requested = set(checkpoints)
    if not requested or min(requested) < 0:
        raise ValueError("checkpoints must contain nonnegative steps")
    with torch.no_grad():
        boundary = model.initial_boundary(episode.placement)
    errors = {}
    for step in range(max(requested) + 1):
        if step:
            boundary = {name: value.detach().requires_grad_() for name, value in boundary.items()}
            boundary = _support_step(model, episode, boundary, lr, create_graph=False)
        if step in requested:
            with torch.no_grad():
                prediction = model(episode.query_x, episode.placement, boundary)
                errors[step] = mse_loss(prediction, episode.query_y).item()
    return errors
