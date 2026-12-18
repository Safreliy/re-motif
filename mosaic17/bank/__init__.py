"""Fixed physical SwiGLU banks, adapted from XVI bank and routing."""
import torch
from torch import nn
from torch.nn import functional as F


def make_maps(layers, k, independent):
    """XVI tied / independent. Each bank is traversed exactly twice."""
    refs = torch.arange(layers * k, device="cpu")
    n = layers * k // 2
    cycle = refs // n
    offsets = [j*k + (1+j if k > 1 else 0) if independent else 0 for j in range(3)]
    return torch.stack([(refs + cycle*s) % n for s in offsets], -1).reshape(layers,k,3)


class Bank(nn.Module):
    def __init__(self, d, width, tile, layers, mode, gated=False, modulation=None):
        super().__init__()
        if layers < 6 or layers % 2 or width % tile or mode not in ("matrix","whole","independent128"):
            raise ValueError((layers,width,tile,mode))
        self.d, self.width, self.tile, self.mode = d, width, tile, mode
        n = layers * (width // tile) // 2
        self.counts = (n,)*3
        for role in "GUD":
            w = nn.Parameter(torch.empty(n,tile,d))
            nn.init.normal_(w, std=(2*layers*width if role == "D" else d)**-.5)
            setattr(self,role,w)
        self.register_buffer("maps", make_maps(layers,width//tile,mode!="whole"))
        self.gate = None
        if gated:
            self.gate = nn.Linear(d,layers,bias=False)
            nn.init.normal_(self.gate.weight,std=.1/d**.5)
        self.mod = None
        if modulation:
            from modulation import Modulation
            self.mod = Modulation(modulation,d,width,tile,depth=layers)

    def pack(self,i):
        g,u,d = (w.index_select(0,idx) for w,idx in
                 zip((self.G,self.U,self.D),self.maps[i].unbind(-1)))
        return torch.cat((g,u)).flatten(0,1), d.flatten(0,1).T

    def forward(self,x,i):
        flat = x.reshape(-1,self.d)
        gu,down = self.pack(i)
        g,u = F.linear(flat,gu).chunk(2,-1)
        h = F.silu(g)*u if self.mod is None else self.mod(flat,g,u,i)
        y = F.linear(h,down).reshape_as(x)
        if self.gate is not None:
            score = F.linear(x,self.gate.weight[i:i+1]).float()
            y = y * (2*torch.sigmoid(-score)).to(y.dtype)
        return y

    def stats(self):
        ids = self.maps.detach().cpu()
        refs = {r: torch.bincount(c.flatten(), minlength=n).tolist()
                for r,c,n in zip("GUD",ids.unbind(-1),self.counts)}
        active = sum(v>0 for row in refs.values() for v in row)*self.tile*self.d
        expanded = ids.numel()*self.tile*self.d
        gate = self.gate.weight.numel() if self.gate is not None else 0
        return dict(mode=self.mode,tile=self.tile,width=self.width,counts=self.counts,
                    maps=ids.tolist(),refs=refs,gate=bool(gate),gate_params=gate,
                    modulation=getattr(self.mod,"mode",None),
                    unique=sum(p.numel() for p in self.parameters()),
                    active_bank=active,expanded_bank=expanded)


def build(variant,d=1024,layers=12,hidden=3072):
    if variant == "narrow_gate":
        return NarrowGate(d,layers,hidden//6)
    if variant == "cstatic":
        variant = "independent128_gate"
    mod = variant if variant.startswith("b_") else None
    mode = "matrix" if mod else variant.removesuffix("_gate")
    width = hidden//3
    tile = width//8 if mode=="independent128" else width
    return Bank(d,width,tile,layers,mode,variant.endswith("_gate"),mod)


class NarrowGate(nn.Module):
    """Same RNG order and initialization as train.build_model('narrow')."""
    def __init__(self,d,layers,width):
        super().__init__()
        from core.model import Primitive
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            p = Primitive(d,width)
            nn.init.normal_(p.up.weight,std=d**-.5)
            nn.init.normal_(p.down.weight,std=(2*layers*width)**-.5)
            self.blocks.append(p)
        self.gate = nn.Linear(d,layers,bias=False)
        nn.init.normal_(self.gate.weight,std=.1/d**.5)

    def forward(self,x,i):
        y = self.blocks[i](x)
        score = F.linear(x,self.gate.weight[i:i+1]).float()
        return y * (2*torch.sigmoid(-score)).to(y.dtype)

    def stats(self):
        n = len(self.blocks)
        return dict(mode="narrow",tile=self.blocks[0].width,width=self.blocks[0].width,
                    maps=[[[i,i,i]] for i in range(n)],gate=True,
                    gate_params=self.gate.weight.numel(),
                    unique=sum(p.numel() for p in self.parameters()))
