"""Interlayer sharing for Tree projections. All activations are local to a call."""
import torch
from torch import nn
from torch.nn import functional as F


MODES = ("shared_aligned", "independent_aligned", "shared", "independent")


class CoordinateMap(nn.Module):
    """I + AB with an identity initialization and trainable residual factors."""

    def __init__(self, width, rank, weight):
        super().__init__()
        kw = {"device": weight.device, "dtype": weight.dtype}
        self.down = nn.Linear(width, rank, bias=False, **kw)
        self.up = nn.Linear(rank, width, bias=False, **kw)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.up(self.down(x))


class SharedRows(nn.Module):
    """Owner of the global and per-stage parameter storages."""

    def __init__(self, nodes, global_rows, stage_rows, stage_size):
        super().__init__()
        edges = global_rows + stage_rows
        self.global_rows = nn.Parameter(nodes[0].weight[:global_rows].detach().clone())
        self.stage_rows = nn.ParameterList(
            nn.Parameter(node.weight[global_rows:edges].detach().clone())
            for node in nodes[::stage_size]
        )


class BankNode(nn.Module):
    def __init__(self, node, index, stage, shared, rank):
        super().__init__()
        self.in_features = node.in_features
        self.out_features = node.out_features
        self.layer_index = index
        self.stage_index = stage
        # The model registers the owner once. The node only holds a reference.
        object.__setattr__(self, "_shared_rows", shared)
        weight = node.weight.detach()
        start = 0 if shared is None else len(shared.global_rows) + len(shared.stage_rows[stage])
        self.local_rows = nn.Parameter(weight[start:].clone())
        width = self.in_features
        self.U = CoordinateMap(width, rank, weight) if rank else nn.Identity()
        self.V = CoordinateMap(width, rank, weight) if rank else nn.Identity()

    def parameter_ids(self):
        local = f"layer[{self.layer_index}].local_rows"
        if self._shared_rows is None:
            return (local,)
        return ("global_rows", f"stage[{self.stage_index}].rows", local)

    def matrices(self):
        shared = self._shared_rows
        if shared is None:
            return (self.local_rows,)
        return (shared.global_rows, shared.stage_rows[self.stage_index], self.local_rows)

    def projection_weight(self):
        """Unaligned weight view for inspection and parameter audits."""
        matrices = self.matrices()
        return matrices[0] if self._shared_rows is None else torch.cat(matrices, dim=0)

    def forward(self, x, *, disable=()):
        """Ablation names are global, stage, local, alignment."""
        aligned = self.U(x) if "alignment" not in disable else x
        projected = F.linear(aligned, self.projection_weight())
        if self._shared_rows is not None and ("global" in disable or "stage" in disable):
            scopes = ("global", "stage", "local")
            projected = torch.cat([
                part if name not in disable else torch.zeros_like(part)
                for name, part in zip(scopes, projected.split([len(part) for part in self.matrices()], -1))
            ], dim=-1)
        elif "local" in disable:
            if self._shared_rows is None:
                projected = torch.zeros_like(projected)
            else:
                edge = self.out_features - len(self.local_rows)
                projected = torch.cat((projected[..., :edge], torch.zeros_like(projected[..., edge:])), -1)
        return self.V(projected) if "alignment" not in disable else projected


def install(model, mode="shared_aligned", rank=8, stage_size=2):
    """Replace B's square, bias-free ff.node modules before optimizer/loading."""
    if mode not in MODES:
        raise ValueError(f"Unknown interlayer bank mode: {mode}")
    if stage_size < 1:
        raise ValueError("stage_size must be positive")
    if mode.endswith("_aligned") and rank < 1:
        raise ValueError("aligned modes need a positive rank")
    if hasattr(model, "interlayer_bank"):
        raise ValueError("interlayer bank is already installed")
    nodes = [block.ff.node for block in model.blocks]
    if not nodes or not isinstance(nodes[0], nn.Linear):
        raise ValueError("interlayer bank requires linear Tree nodes")
    width = nodes[0].in_features
    if any(not isinstance(node, nn.Linear) or node.bias is not None
           or (node.out_features, node.in_features) != (width, width) for node in nodes):
        raise ValueError("expected square bias-free Tree nodes of a common width")
    shared = None
    if mode.startswith("shared"):
        if width < 4:
            raise ValueError("sharing requires node width at least four")
        global_rows = max(1, width * 4 // 10)
        stage_rows = max(1, width * 3 // 10)
        shared = SharedRows(nodes, global_rows, stage_rows, stage_size)
    model.add_module("interlayer_bank", shared)
    rank = min(rank, width) if mode.endswith("_aligned") else 0
    for i, (block, node) in enumerate(zip(model.blocks, nodes)):
        block.ff.node = BankNode(node, i, i // stage_size, shared, rank)
    return model
