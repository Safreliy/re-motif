"""Sparse inference controls over the same independent MoE weights."""

import torch
import torch.nn.functional as F


class SparseExperts:
    """Keep expert slices ready for grouped prefill and batched decode."""

    def __init__(self, ff, dtype):
        if ff.kind not in ("moe", "wide"):
            raise ValueError("This control requires an independent MoE")
        self.router = ff.router
        self.up = ff.up.weight.unflatten(0, (4, -1)).to(dtype)
        self.down = ff.down.weight.unflatten(1, (4, -1)).permute(1, 0, 2).to(dtype).contiguous()

    def __call__(self, x, grouped):
        rows = x.flatten(0, -2)
        scores, ids = self.router(rows).float().topk(2)
        mixture = (2 * scores.softmax(-1)).to(self.up.dtype)
        rows = rows.to(self.up.dtype)
        if grouped:
            output = self.grouped(rows, ids, mixture)
        else:
            output = self.batched(rows, ids, mixture)
        return output.reshape_as(x)

    def grouped(self, rows, ids, mixture):
        output = rows.new_zeros(rows.shape, dtype=torch.float32)
        for expert, (up, down) in enumerate(zip(self.up, self.down)):
            tokens, slots = torch.where(ids == expert)
            hidden = F.silu(F.linear(rows[tokens], up)) * mixture[tokens, slots, None]
            output.index_add_(0, tokens, F.linear(hidden, down).float())
        return output.to(self.up.dtype)

    def batched(self, rows, ids, mixture):
        up = self.up[ids].flatten(0, 1)
        down = self.down[ids].flatten(0, 1)
        inputs = rows[:, None, :, None].expand(-1, ids.shape[1], -1, -1).flatten(0, 1)
        hidden = F.silu(torch.bmm(up, inputs).squeeze(-1))
        hidden = hidden * mixture.flatten()[:, None]
        result = torch.bmm(down, hidden.unsqueeze(-1)).squeeze(-1)
        return result.float().unflatten(0, ids.shape).sum(1).to(self.up.dtype)
