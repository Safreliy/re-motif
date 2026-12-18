"""Fixed-budget 128-channel SwiGLU bank, extending XVII independent128."""
import re
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (512, 640, 768, 896, 1024, 1536)
N, TILE, DEPTH = 48, 128, 12


def layout(width):
    """Physical fragment indices by layer and role, zero-based."""
    if width not in WIDTHS:
        raise ValueError(width)
    k = width // TILE
    return [{r: [(t + (t // N) * (j*k + j + 1)) % N
                 for t in range(i*k, (i+1)*k)]
             for j, r in enumerate("GUD")} for i in range(DEPTH)]


class WidthBank(nn.Module):
    def __init__(self, d, width, untied=False, gated=False, local="none"):
        super().__init__()
        rows = layout(width)
        self.d, self.width, self.tile = d, width, TILE
        self.untied, self.mode = untied, "width_untied" if untied else "width"
        self.k = width // TILE
        n = DEPTH * self.k if untied else N
        self.counts = (n,) * 3
        source = torch.tensor([list(zip(*(row[r] for r in "GUD"))) for row in rows],
                              dtype=torch.long)
        ids = torch.arange(n).reshape(DEPTH, self.k, 1).expand(-1,-1,3).clone() if untied else source
        self.register_buffer("maps", ids)
        self.starts = [[a[0] if a == list(range(a[0], a[0]+self.k)) else None
                        for a in row] for row in ids.transpose(1,2).tolist()]
        for j, role in enumerate("GUD"):
            w = torch.empty(N, TILE, d)
            nn.init.normal_(w, std=(2*DEPTH*width if role == "D" else d)**-.5)
            if untied:
                w = w.index_select(0, source[:,:,j].flatten())
            setattr(self, role, nn.Parameter(w))
        self.gate = None
        if gated:
            self.gate = nn.Linear(d, DEPTH, bias=False)
            nn.init.normal_(self.gate.weight, std=.1/d**.5)
        self.local_mode = local
        self.local = None
        if local != "none":
            if __package__:
                from .local_b import LocalB
            else:
                from local_b import LocalB
            self.local = nn.ModuleList(LocalB(local,d,width,i) for i in range(DEPTH))
        self.use_views = False

    def matrices(self, i):
        for w, idx, start in zip((self.G,self.U,self.D), self.maps[i].unbind(-1), self.starts[i]):
            if self.use_views and start is not None:
                yield w.narrow(0, start, self.k).flatten(0,1)
            else:
                yield w.index_select(0, idx).flatten(0,1)

    def pack(self, i):
        g, u, d = self.matrices(i)
        return torch.cat((g,u)), d.T

    def forward(self, x, i):
        flat = x.reshape(-1, self.d)
        if self.use_views:
            wg, wu, wd = self.matrices(i)
            g, u = F.linear(flat, wg), F.linear(flat, wu)
            down = wd.T
        else:
            gu, down = self.pack(i)
            g, u = F.linear(flat, gu).chunk(2,-1)
        h = F.silu(g)*u
        if self.local is not None:
            h = self.local[i].pre_d(h)
        y = F.linear(h, down)
        if self.local is not None:
            y = self.local[i].post_d(y,h)
        y = y.reshape_as(x)
        if self.gate is not None:
            score = F.linear(x, self.gate.weight[i:i+1]).float()
            y = y * (2*torch.sigmoid(-score)).to(y.dtype)
        return y

    def stats(self):
        ids = self.maps.detach().cpu()
        refs = {r: torch.bincount(col.flatten(), minlength=n).tolist()
                for r,col,n in zip("GUD", ids.unbind(-1), self.counts)}
        active = sum(v>0 for row in refs.values() for v in row)*self.tile*self.d
        expanded = ids.numel()*self.tile*self.d
        return dict(mode=self.mode,tile=self.tile,width=self.width,counts=self.counts,
                    maps=ids.tolist(),refs=refs,gate=self.gate is not None,
                    gate_params=0 if self.gate is None else self.gate.weight.numel(),
                    modulation=self.local_mode, unique=sum(p.numel() for p in self.parameters()),
                    active_bank=active,expanded_bank=expanded,
                    ffn_linear_train_flops_per_token=6*expanded)


def build(variant,d=1024,layers=12,hidden=3072):
    match = re.fullmatch(r"w(\d+)(_untied)?(_gate)?(?:_b_(diag_out|diag|perm|rank8))?", variant)
    if not match or layers != DEPTH or hidden != 3072:
        raise ValueError((variant,layers,hidden))
    width, untied, gate, local = match.groups()
    return WidthBank(d,int(width),bool(untied),bool(gate),local or "none")
