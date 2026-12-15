"""Address = donor layer * groups_per_layer + donor slot, zero based."""
import torch


def triplet(layer):
    a, b = layer.intermediate.dense, layer.output.dense
    return a.weight, a.bias, b.weight.T


@torch.no_grad()
def bake(model, routes, gains=None):
    """Static expansion into copies, keeping the recipient output bias and LN."""
    layers = model.encoder.layer
    routes = torch.as_tensor(routes, dtype=torch.long, device='cpu')
    L, G = routes.shape
    if L != len(layers) or G < 1 or routes.min() < 0 or routes.max() >= L * G:
        raise ValueError("bad address table")
    gains = torch.ones_like(routes, dtype=torch.float) if gains is None else torch.as_tensor(gains)
    if gains.shape != routes.shape or not gains.isfinite().all():
        raise ValueError("bad coefficients")
    for k in range(3):
        dst = [triplet(layer)[k] for layer in layers]
        src = torch.stack(dst).flatten(0, 1).unflatten(0, (L*G, -1))
        for i, row in enumerate(routes.to(src.device)):
            x = src.index_select(0, row)
            if k == 2:
                x.mul_(gains[i].to(x)[:, None, None])
            dst[i].copy_(x.flatten(0, 1))
        del src
    return model
