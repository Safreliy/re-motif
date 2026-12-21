"""A short recurrent draft path through live J30 bank tensors."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


class ComposedDraft(nn.Module):
    def __init__(self, model, head, *, controls="shared", layers=(0, 24), width=64):
        super().__init__()
        if controls not in {"shared", "private_copy", "no_bank"}:
            raise ValueError("Unknown draft control")
        self.layers = layers
        self.controls = controls
        banks = tuple(model.layers[i].mlp.experts.bank for i in layers)
        # Keep borrowed modules out of state_dict and optimizer parameter groups.
        object.__setattr__(self, "banks", deepcopy(banks) if controls == "private_copy" else banks)
        object.__setattr__(self, "embedding", model.embed_tokens)
        object.__setattr__(self, "head", head)
        self.sources = banks
        hidden = banks[0].gate.shape[-1]
        channels = [b.gate.shape[0] * b.gate.shape[1] for b in banks]
        if any(b.gate.shape[-1] != hidden for b in banks):
            raise ValueError("Mismatched bank hidden dimension")
        kw = {"device": banks[0].gate.device, "dtype": torch.float32}
        self.merge = nn.Linear(hidden * 2, width, bias=False, **kw)
        self.project = nn.Linear(width, hidden, bias=False, **kw)
        self.mix = nn.ParameterList(nn.Parameter(torch.ones(c, **kw)) for c in channels)
        self.register_buffer("frequent", torch.empty(0, device=kw["device"], dtype=torch.long),
                             persistent=False)

    def state_step(self, state, token):
        with torch.no_grad():
            embedded = self.embedding(token).float()
        merged = self.project(F.silu(self.merge(torch.cat((state.float(), embedded), dim=-1))))
        hidden = state.float() + merged
        for bank, mix in zip(self.banks, self.mix, strict=True):
            if self.controls == "no_bank":
                hidden = hidden + mix.sum() * 0.0
                continue
            x = hidden.to(bank.gate.dtype)
            mid = F.silu(x @ bank.gate.flatten(0, 1).T) * (x @ bank.up.flatten(0, 1).T)
            hidden = hidden + ((mid * mix.to(mid.dtype)) @ bank.down.flatten(0, 1)).float()
        return hidden

    def score(self, hidden, candidates):
        with torch.no_grad():
            rows = self.head.rows(candidates)
        if candidates.ndim == 1:
            return F.linear(hidden.to(rows.dtype), rows).float()
        return torch.einsum("...d,...kd->...k", hidden.to(rows.dtype), rows).float()

    @torch.no_grad()
    def propose(self, frame, history, count, eos):
        state = frame.hidden[-1:]
        top = frame.logits[-1].topk(min(128, frame.logits.shape[-1])).indices
        shortlist = torch.cat((top, self.frequent)).unique(sorted=True)
        predictions = []
        token = history[-1]
        for _ in range(count):
            consumed = shortlist.new_tensor([token])
            state = self.state_step(state, consumed)
            token = int(shortlist[self.score(state, shortlist).argmax(-1).item()].item())
            predictions.append(token)
            if token in eos:
                break
        return predictions

    def inventory(self):
        names = ("gate", "up", "down")
        def same_storage(left, right):
            return left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        linkage = []
        for index, source, used in zip(self.layers, self.sources, self.banks, strict=True):
            for name in names:
                linked = same_storage(getattr(source, name), getattr(used, name))
                linkage.append({"layer": index, "tensor": name, "same_storage": linked,
                                "nbytes": getattr(used, name).nbytes})
        # A copy control physically duplicates the entire module, including unused maps.
        copied = sum(t.nbytes for b in self.banks for t in b.state_dict().values())
        return {"bank_links": (linkage if self.controls != "no_bank" else []), "connector_parameters": sum(
            p.numel() for p in self.parameters()), "connector_bytes": sum(
            p.nbytes for p in self.parameters()), "copied_bank_bytes": (
                copied if self.controls == "private_copy" else 0),
            "candidate_ids_bytes": self.frequent.nbytes, "control": self.controls}
