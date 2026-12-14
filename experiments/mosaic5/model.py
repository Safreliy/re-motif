"""Mosaic V. Compile shared scalar stencils into residual convolution kernels."""

import copy
import torch
from torch import nn
from torch.nn import functional as F

BASE = 16
LIMIT = 32
DILATIONS = (1, 1, 2, 2, 3, 3)
GROUPS = 4
# row-major dy,dx offsets. Port 4 is always the centre.
PORTS = ((3, 4, 5), (1, 4, 7), (0, 4, 8), (2, 4, 6),
         (1, 3, 4, 5, 7), (0, 2, 4, 6, 8), tuple(range(9)), tuple(range(9))) * 2


def compile_defs(defs):
    """Linear DAG on one neighbourhood. Output p is a matrix mapping bank to 9 taps.
    defs list one entry per new component. Its output ports get consecutive IDs.
    Each output merges two child outputs with separate input wiring.
    """
    eye = torch.eye(BASE * 9).reshape(BASE, 9, -1)
    outputs = []
    for a, ports in enumerate(PORTS):
        mask = torch.zeros(9, 1)
        mask[list(ports)] = 1
        outputs.append(eye[a] * mask)
    for definition in defs:
        new = []
        for output in definition:
            op = torch.zeros_like(outputs[0])
            for child, binding, gain in output:
                if not (0 <= child < len(outputs) and len(binding) == 9
                        and all(0 <= k < 9 for k in binding)):
                    raise ValueError("invalid child or input binding")
                op.index_add_(0, torch.tensor(binding), outputs[child] * gain)
            new.append(op)
        outputs.extend(new)
    if len(outputs) > LIMIT:
        raise ValueError("too many ports")
    return torch.stack(outputs)


class Bank(nn.Module):
    def __init__(self, width, pyramid=False):
        super().__init__()
        side = 2 if pyramid else 4
        self.patch = nn.Sequential(nn.Conv2d(3, width, side, side, bias=False),
                                   nn.BatchNorm2d(width), nn.SiLU())
        self.taps = nn.Parameter(torch.randn(BASE, 9))
        self.mix = nn.Parameter(torch.randn(len(DILATIONS), width, width) / width**.5)
        self.norm = nn.ModuleList(nn.BatchNorm2d(width) for _ in DILATIONS)


class Heads(nn.Module):
    def __init__(self, tasks, inputs, classes):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(tasks, inputs, classes))
        self.bias = nn.Parameter(torch.zeros(tasks, 1, classes))
        nn.init.uniform_(self.weight, -inputs**-.5, inputs**-.5)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)


class Mosaic(nn.Module):
    def __init__(self, classes=5, spatial=True, growth=False, width=64, tasks=1,
                 skip=False, unit=False, pyramid=False):
        super().__init__()
        if width % GROUPS:
            raise ValueError("width must be divisible by four")
        self.spatial, self.growth, self.width = spatial, growth, width
        if unit and spatial:
            raise ValueError("unit control is only defined for the isolated graph")
        self.skip, self.unit = skip, unit
        self.pyramid = pyramid
        self.bank = Bank(width, pyramid)
        self.tasks = tasks
        self.head = nn.Linear(width * 4, classes) if tasks == 1 else Heads(tasks, width * 4, classes)
        self.defs = []
        self.register_buffer("expansion", compile_defs([]), persistent=False)
        shape = (len(DILATIONS), width, GROUPS)
        # Source tasks begin with the same prior but independent trainable decisions.
        initial = torch.zeros(*shape, LIMIT).scatter_(-1, torch.randint(BASE, (*shape, 1)), 1.)
        self.routes = nn.Parameter(initial if tasks == 1 else initial.repeat(tasks, 1, 1, 1, 1))
        self.frozen = False

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.bank.eval()
        return self

    def transfer(self, classes):
        task = copy.deepcopy(self)
        task.frozen = True
        task.bank.requires_grad_(False).eval()
        task.head = nn.Linear(self.width * 4, classes).to(self.routes)
        task.tasks = 1
        prior = self.routes.detach() if self.tasks == 1 else self.routes.detach().mean(0)
        task.routes = nn.Parameter(prior.clone())
        task.set_map(task.hard_map())
        return task.train()

    def set_defs(self, defs):
        if defs and not self.growth:
            raise ValueError("growth disabled")
        self.expansion = compile_defs(defs).to(self.routes)
        self.defs = copy.deepcopy(defs)

    def hard_map(self):
        n = self.expansion.size(0)
        return dict(width=self.width, growth=self.growth, spatial=self.spatial, tasks=self.tasks,
                    skip=self.skip, unit=self.unit,
                    defs=copy.deepcopy(self.defs), ids=self.routes[..., :n].argmax(-1).tolist(),
                    **({"pyramid": True} if self.pyramid else {}))

    @torch.no_grad()
    def set_map(self, spec):
        if (spec["width"], spec["spatial"], spec["growth"]) != (self.width, self.spatial, self.growth):
            raise ValueError("wrong model")
        if (spec.get("skip", False), spec.get("unit", False)) != (self.skip, self.unit):
            raise ValueError("wrong skip or local normalization mode")
        if spec.get("pyramid", False) != self.pyramid:
            raise ValueError("wrong input resolution")
        self.set_defs(spec["defs"])
        ids = torch.tensor(spec["ids"], dtype=torch.long, device=self.routes.device)
        if ids.shape != self.routes.shape[:-1] or ids.max() >= len(self.expansion) or ids.min() < 0:
            raise ValueError("invalid map")
        self.routes.zero_().scatter_(-1, ids.unsqueeze(-1), 1.)
        return self

    def kernels(self, hard=True):
        # The normalized stencil of a multi-output type is selected by port ID.
        taps = F.normalize((self.expansion.flatten(0, 1) @ self.bank.taps.reshape(-1)).view(-1, 9), dim=1)
        scores = self.routes[..., :len(taps)]
        if hard and not (torch.is_grad_enabled() and scores.requires_grad):
            stencil = taps.index_select(0, scores.argmax(-1).flatten()).view(*scores.shape[:-1], 9)
        else:
            p = scores.softmax(-1)
            if hard:
                choice = torch.zeros_like(p).scatter_(-1, scores.argmax(-1, keepdim=True), 1.)
                p = choice + (p - p.detach())
            stencil = p @ taps
        return self._mix(stencil)

    def _mix(self, stencil):
        w = self.width
        mix = self.bank.mix.view(len(DILATIONS), w, GROUPS, w // GROUPS, 1)

        def apply(s, matrix, side):
            weights = (matrix * s.unsqueeze(-2)).view(self.tasks, -1, w, w, side, side)
            if self.tasks == 1:
                return weights[0]
            return weights.transpose(0, 1).flatten(1, 2)

        if self.spatial:
            return apply(stencil, mix, 3)
        start = 2 if self.pyramid else 0
        center = stencil[..., start:, :, :, :].sum(-1, keepdim=True)
        if self.unit:
            center = torch.where(center >= 0, 1., -1.) + (center - center.detach())
        late = apply(center, mix[start:], 1)
        if not self.pyramid:
            return late
        early = apply(stencil[..., :2, :, :, :], mix[:2], 3)
        return (*early.unbind(), *late.unbind())

    @staticmethod
    def _isolated_fine(data, weight, groups):
        # SIMD across isolated 4x4 RGB tiles. Each tile contains 2x2 fine cells.
        batch, channels = data.shape[:2]
        tiles = data.reshape(batch, channels, 8, 2, 8, 2).permute(0, 2, 4, 1, 3, 5)
        tiles = tiles.reshape(-1, channels, 2, 2)
        out = F.conv2d(tiles, weight, padding=1, groups=groups)
        return out.reshape(batch, 8, 8, channels, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape_as(data)

    def forward(self, x, hard=True, trace=False):
        t, w = self.tasks, self.width
        if t > 1:
            if x.dim() != 5 or x.shape[0] != t:
                raise ValueError("expected [tasks,batch,3,32,32]")
            b = x.shape[1]
            x = x.transpose(0, 1).flatten(0, 1)
        x = self.bank.patch(x)
        patch = x
        acts = {"patch": x} if trace else None
        weights = self.kernels(hard)
        for i, dilation in enumerate(DILATIONS):
            if self.pyramid and i == 2:
                x = F.avg_pool2d(x, 2)
                if self.skip:
                    patch = F.avg_pool2d(patch, 2)
                if trace:
                    acts["pool"] = x
            data = x.reshape(b, t * w, *x.shape[-2:]) if t > 1 else x
            if self.pyramid and not self.spatial and i < 2:
                z = self._isolated_fine(data, weights[i], t).reshape_as(x)
            else:
                z = F.conv2d(data, weights[i], padding=dilation if self.spatial else 0,
                             dilation=dilation, groups=t).reshape_as(x)
            merge = x + self.bank.norm[i](z)
            if self.skip and i == len(DILATIONS) - 1:
                merge = merge + patch
            x = F.silu(merge)
            if trace:
                acts[f"level{i}"] = x
        readout = F.avg_pool2d(x, 4)
        features = readout.flatten(1)
        if t > 1:
            features = features.view(b, t, -1).transpose(0, 1)
        logits = self.head(features)
        if trace:
            acts["readout"] = readout
            if t > 1:
                acts = {k: v.view(b, t, *v.shape[1:]).transpose(0, 1) for k, v in acts.items()}
            return logits, acts
        return logits
