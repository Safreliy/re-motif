"""Optional section 7 outer loss for a follow-up training ablation."""

import torch
from torch.func import functional_call
from torch.nn.functional import mse_loss

from nsgraph.training import adapt_boundary, episode_loss


def auxiliary_transfer_loss(model, source, target, *, bank, boundary_steps, boundary_lr,
                            core_lr, weight, mode="full"):
    """Combine ordinary query losses with absolute target query loss after one core SGD step.

    Only source support labels enter the core step. Both adapted boundaries
    are held fixed for that step and for the post-step query. The ordinary
    terms retain their usual boundary meta-gradients. A caller supplies a
    predeclared pairing of training episodes and owns the optimizer.
    """
    if core_lr < 0 or weight < 0:
        raise ValueError("Core learning rate and auxiliary weight must be nonnegative")
    if not all(model.core_occurrences(episode.placement, bank) for episode in (source, target)):
        raise ValueError("The selected bank must occur in both training contexts")
    normal = (
        episode_loss(model, source, steps=boundary_steps, lr=boundary_lr, mode=mode)
        + episode_loss(model, target, steps=boundary_steps, lr=boundary_lr, mode=mode)
    ) / 2
    if weight == 0:
        return normal

    source_boundary, target_boundary = (
        {key: tensor.detach() for key, tensor in
         adapt_boundary(model, episode, steps=boundary_steps, lr=boundary_lr, mode="first_order").items()}
        for episode in (source, target)
    )
    params = dict(model.named_parameters())
    names = model.core_parameter_names(bank)
    source_loss = mse_loss(model(source.support_x, source.placement, source_boundary), source.support_y)
    gradients = torch.autograd.grad(
        source_loss, [params[key] for key in names],
        create_graph=(mode == "full"), retain_graph=(mode == "full"), materialize_grads=True,
    )
    changed = {key: params[key] - core_lr * gradient
               for key, gradient in zip(names, gradients, strict=True)}
    prediction = functional_call(model, changed, (target.query_x, target.placement, target_boundary))
    return normal + weight * mse_loss(prediction, target.query_y)
