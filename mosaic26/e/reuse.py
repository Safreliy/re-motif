"""Call-local reuse for a routed nonlinear bank."""

import torch.nn.functional as F


def routed_shared(ff, x, projected, route_ids, mixture, recipe):
    """Mix the two selected recipes using one shared activation per input.

    The repeated control recomputes the same nonlinear bank for the second
    route slot. Both methods use the first projection for private features.
    There are no persistent activation caches, including across shared layers.
    """
    coefficients = recipe[route_ids].float() * mixture.float().unsqueeze(-1)
    first = ff.bank(projected).float()
    if ff.reuse:
        shared = first * coefficients.sum(dim=-2).unsqueeze(-1)
    else:
        shared_weight = ff.up.weight[:ff.shared]
        shared_bias = None if ff.up.bias is None else ff.up.bias[:ff.shared]
        repeated = F.silu(F.linear(x, shared_weight, shared_bias))
        second = ff.bank(repeated).float()
        shared = (
            first * coefficients[..., 0, :, None]
            + second * coefficients[..., 1, :, None]
        )
    return shared.to(projected.dtype)
