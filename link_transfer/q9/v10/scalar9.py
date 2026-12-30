"""Q9 scalar controls. No table addresses beyond mixed codes and row number."""
import torch
import q8
from q8 import BF, require
from torch import nn

# Q8 modes 0..4, direct Q8 5, direct Q9 6. Fixed layouts, no padding.
DENSE = 7
LUT = {'lut': 4, 'lut1': 1, 'lut16': 16, 'pivot_lut': 4}
FORMATS = {8: 4, 9: 1, 10: 16, 11: 0, 12: 4}
ARMS = ('scale', 'norm', 'center', 'dense', 'pivot', 'pivot_scale', *LUT)


def midpoint(high, k):
    # Implicit in the paid bit depth. Per row, never an extra index.
    return (1.+high.float()[:, None])*(k//2)


def decode(q, high, bank, pivot=None):
    code = q.code
    levels = code.float()
    if pivot is not None:
        levels = levels-pivot
    if bank is not None:
        index = (code >> high.byte()[:, None]).long()
        correction = bank.repeat_interleave(len(code)//len(bank), dim=0).to(BF).float().gather(1, index)
        levels = levels+correction
    levels = levels.reshape(*q.offset.shape, 64)
    return (q.offset.float()[..., None]+q.scale.float()[..., None]*levels).reshape_as(code).to(BF)


def read(f, mode, shape, device):
    n, width = shape
    if mode == DENSE:
        return tuple(q8.read_tensor(f, shape, device) for _ in range(2))
    rows = FORMATS[mode]
    require(not rows or n % rows == 0, 'LUT grouping')
    pair = q8.Pair.read(f, 'mixed', n, width, device)
    return tuple(decode(q, high, q8.read_tensor(f, (n//rows, k), device) if rows else None,
                        midpoint(high, k) if mode in (11, 12) else None)
                 for q, high, k in zip((pair.gate, pair.up), pair.mask, (8, 16)))


def budget(arm, n, cap):
    return cap - (48*(n//LUT[arm]) if arm in LUT else 0)


class Block(nn.Module):
    def __init__(self, arm, q, high, w, x, k):
        super().__init__()
        self.code, self.high = q.code, high
        self.a, self.b = q.offset.float(), q.scale.float()
        self.shift = nn.Parameter(torch.zeros_like(self.a))
        self.scale = nn.Parameter(torch.zeros_like(self.b))
        self.table = None
        self.pivot = midpoint(high, k) if arm.startswith('pivot') else None
        if self.pivot is not None:
            self.a = self.a+self.b*self.pivot
        if arm in ('scale', 'pivot_scale'):
            self.center, self.gain = (0. if self.pivot is None else -self.pivot), self.b
            self.factor = self.b
            return
        # Orthogonal offset and slope directions. Unit Adam steps in each
        # produce updates of similar RMS even across 3, 4 and 5 bit groups.
        code = self.code.float().reshape(*self.a.shape, 64)
        std, self.center = torch.std_mean(code, dim=-1, unbiased=False)
        if self.pivot is not None:
            self.center = self.center-self.pivot
        self.gain = self.b if arm == 'center' else self.b*std.clamp_min(.5)
        self.factor = self.gain/std.clamp_min(.5)
        if arm in LUT:
            # Fit a shrunk, activation-weighted level correction in local
            # step units. High precision rows retain their paid low bit.
            group = LUT[arm]
            n = len(w)//group
            require(n*group == len(w), 'LUT grouping')
            index = (self.code >> high.byte()[:, None]).long().reshape(n, -1)
            residual = (w.float()-q.decode().float()).reshape_as(code)/self.b.clamp_min(1e-9)[..., None]
            imp = x.float().square().mean(0)
            wt = ((imp / imp.mean().clamp_min(1e-12)) + .01).expand_as(w).reshape_as(code)
            def bins(v):
                return v.new_zeros(n, k).scatter_add_(1, index, v.reshape(n, -1))
            self.table = nn.Parameter((bins(residual*wt)/(bins(wt)+8)).clamp(-.35, .35))

    def hard(self):
        db = self.factor*self.scale
        a = self.a + self.gain*self.shift - self.center*db
        return q8.Quant(self.code, a.to(BF), (self.b+db).to(BF))

    def forward(self):
        q = self.hard()
        if self.table is None and self.pivot is None:
            return q.decode()
        return decode(q, self.high, self.table, self.pivot)


class RestNorm(Block):
    """Projection interface for unselected Q9 rows, with the norm coordinates."""
    def __init__(self, q):
        super().__init__('norm', q, None, None, None, None)

    def quant(self):
        return self.hard()


class Scalar(nn.Module):
    def __init__(self, arm, pairs, weights, xs, cfg):
        super().__init__()
        self.arm, self.cfg = arm, cfg
        self.masks = {i: p.mask for i, p in pairs.items()}
        self.layers = nn.ModuleDict()
        self.mode = {'dense': DENSE, 'lut': 8, 'lut1': 9, 'lut16': 10,
                     'pivot': 11, 'pivot_scale': 11, 'pivot_lut': 12}.get(arm, 4)
        for i, (g, u, _) in weights.items():
            if arm == 'dense':
                self.layers[str(i)] = nn.ParameterList([nn.Parameter(w.float()) for w in (g, u)])
            else:
                p = pairs[i]
                require(p.mode == 'mixed', 'scalar requires mixed')
                self.layers[str(i)] = nn.ModuleList([
                    Block(arm, q, h, w, xs[i], k)
                    for q, h, w, k in zip((p.gate, p.up), p.mask, (g, u), (8, 16))])

    def param_groups(self):
        lr = self.cfg['lr']
        if self.arm == 'dense':
            return [dict(params=list(self.parameters()), lr=self.cfg.get('dense_lr', 2.e-5), name='dense')]
        blocks = [p for layer in self.layers.values() for p in layer]
        groups = []
        for name, rate in [('shift', lr), ('scale', self.cfg.get('scale_lr') or lr),
                           ('table', self.cfg.get('lut_lr') or 4*lr)]:
            params = [getattr(p, name) for p in blocks if getattr(p, name) is not None]
            if params:
                groups.append(dict(params=params, lr=rate, name=name))
        return groups

    def weights(self, i):
        layer = self.layers[str(i)]
        return tuple(p.to(BF) if self.mode == DENSE else p() for p in layer)

    def write(self, f, i):
        if self.mode == DENSE:
            for w in self.weights(i):
                q8.write_tensor(f, w)
        else:
            g, u = self.layers[str(i)]
            q8.Pair('mixed', self.masks[i], g.hard(), u.hard()).write(f)
            if g.table is not None:
                for p in (g, u):
                    q8.write_tensor(f, p.table.to(BF))

    def event(self, step, opt):
        return None

    def stats(self):
        return {i: dict(mode=self.mode, table_group=LUT.get(self.arm),
                        table_bytes=sum(p.numel()*2 for k, p in layer.named_parameters() if k.endswith('table')),
                        trainable=sum(p.numel() for p in layer.parameters()),
                        promoted=int(self.masks[int(i)].sum()) if self.masks else None)
                for i, layer in self.layers.items()}
