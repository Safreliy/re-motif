"""Slow causal adaptation of the first stage of hier_both."""
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .hierarchy import Hierarchy, normalize
else:
    from hierarchy import Hierarchy, normalize


def build(cfg):
    return Adaptive(cfg)


def stage_normalize(x, kind):
    if kind == "layer":
        return F.layer_norm(x, (x.shape[-1],), eps=1e-6)
    return normalize(x)


class Adaptive(Hierarchy):
    def __init__(self, cfg):
        super().__init__(cfg)
        if (cfg.ports != 4 or not self.stage_skip or self.stage_scale != "dense"
                or self.stage_gain != 1 or self.gain is not None or self.stage_norm not in ("rms", "layer")):
            raise ValueError("adaptive requires hier_both, four ports and unit gain")
        o = cfg.options
        self.mode = o.get("mode", "fixed")
        self.interval = o.get("interval", 128)
        self.warmup = o.get("warmup", 64)
        self.freeze = o.get("freeze", 2048)
        self.margin = o.get("margin", .05)
        if (self.mode not in ("fixed", "slow", "balanced") or self.interval < 1
                or not 1 <= self.warmup < self.freeze or not 0 <= self.margin < 1):
            raise ValueError("invalid router configuration")
        self.groups = cfg.blocks // cfg.ports
        if self.mode == "balanced" and cfg.layers % self.groups:
            raise ValueError("balanced requires equal repetitions per candidate pair")
        # Alternate the first-stage port across repeated uses of the same pair.
        port = torch.arange(cfg.layers) // (cfg.blocks // cfg.ports) % 2
        # Replay the frozen map from the exploratory balanced pilot, from scratch.
        if o.get("replay223", False):
            if self.mode != "fixed" or (cfg.layers, cfg.blocks) != (6, 8):
                raise ValueError("replay223 requires fixed with six layers, eight blocks")
            port = torch.tensor([0, 0, 0, 0, 1, 1])
        self.register_buffer("first", self.routes.gather(1, port[:, None]))
        self.register_buffer("score", torch.zeros(cfg.layers, 2))
        self.register_buffer("counts", torch.zeros_like(self.routes[:, :2]))
        self.register_buffer("changes", torch.zeros(cfg.layers, dtype=torch.long))
        self.register_buffer("last", torch.tensor(0))
        self.register_buffer("step", torch.tensor(0))
        self._step = 0
        self._sample = False

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._step = int(self.step)

    def active_weights(self):
        return len(self.routes) * 9 * self.bank.down[0].numel()

    @torch.no_grad()
    def _observe(self, x, layer):
        # Probe two input projections on <=64 positions only. No down projections.
        x = x.flatten(0, -2)
        sample = x[::max(1, (len(x)+63)//64)]
        up = self.bank.up.index_select(0, self.routes[layer, :2])
        a, b = F.linear(sample, up.flatten(0, 1)).view(len(sample), 2, -1).chunk(2, -1)
        energy = (F.silu(a)*b).float().square().mean((0, 2))
        self.score[layer].lerp_(energy, 1. if self._step == self.warmup else .5)

    @torch.no_grad()
    def _choose(self):
        candidates = self.routes[:, :2]
        used = candidates.eq(self.first)
        self.counts.add_(used * (self.step - self.last))
        self.last.copy_(self.step)
        adjusted = self.score * (1 + self.margin * used)
        if self.mode == "balanced":
            # Assign second ports to the best relative fits within each group.
            # Each group has the same quota as the initial static assignment.
            ratio = adjusted[:, 1] / adjusted[:, 0].clamp_min(1e-12)
            fit = ratio.reshape(-1, self.groups)
            indices = fit.topk(len(fit)//2, dim=0).indices
            winner = torch.zeros_like(fit, dtype=torch.long).scatter_(0, indices, 1)
            winner = winner.reshape(-1, 1)
        else:
            winner = adjusted.argmax(1, keepdim=True)
        new = candidates.gather(1, winner)
        self.changes.add_(new.ne(self.first).flatten())
        self.first.copy_(new)

    def forward(self, x, layer):
        if self.training and torch.is_grad_enabled():
            if layer == 0:
                if self.mode != "fixed":
                    if (self.warmup <= self._step < self.freeze
                            and (self._step-self.warmup) % self.interval == 0):
                        self._choose()
                    self._sample = (self.warmup <= self._step+1 < self.freeze and
                                    (self._step+1-self.warmup) % self.interval == 0)
                self._step += 1
                self.step.add_(1)
            if self._sample:
                self._observe(x.detach(), layer)
        y = self.bank(x, self.first[layer])
        return self.bank(stage_normalize(x+y, self.stage_norm), self.routes[layer, 2:])

    def active(self):
        return torch.cat((self.first, self.routes[:, 2:]), 1)

    def graph(self):
        active = self.active().tolist()
        counts = self.counts + (self.step-self.last)*self.routes[:, :2].eq(self.first)
        freq = [0]*len(self.bank.up)
        for row, pair in zip(self.routes.tolist(), counts.tolist()):
            for addr, n in zip(row, pair+[self._step]*2):
                freq[addr] += n
        live = [sum(row.count(i) for row in active) for i in range(len(freq))]
        return dict(kind="adaptive", mode=self.mode, routes=active, candidates=self.routes.tolist(),
                    steps=self._step, switches=self.changes.tolist(), train_calls=freq,
                    live_calls=live, unused=live.count(0), stage_skip=True, stage_scale="dense",
                    stage_norm=self.stage_norm, stage_widths=[1, 2], warmup=self.warmup, freeze=self.freeze,
                    interval=self.interval, margin=self.margin, score=self.score.tolist(),
                    graph_bytes=sum(b.nbytes for b in self.buffers()))

    def pack(self):
        return Packed(self).eval()


class Stage(nn.Module):
    def __init__(self, bank, ids):
        super().__init__()
        self.n = len(ids)
        self.register_buffer("up", bank.up.detach().index_select(0, ids).flatten(0, 1))
        down = bank.down.detach().index_select(0, ids)
        self.register_buffer("down", down.transpose(0, 1).flatten(1).contiguous())

    def forward(self, x):
        z = F.linear(x, self.up).unflatten(-1, (self.n, -1))
        a, b = z.chunk(2, -1)
        return F.linear((F.silu(a)*b).flatten(-2), self.down)


class Packed(nn.Module):
    """Inference snapshot. One independent copy per stage occurrence."""
    def __init__(self, source):
        super().__init__()
        self.stage_norm = source.stage_norm
        self.stages = nn.ModuleList(Stage(source.bank, ids)
                                    for row in source.active() for ids in row.split([1, 2]))

    def forward(self, x, layer):
        y = self.stages[2*layer](x)
        return self.stages[2*layer+1](stage_normalize(x+y, self.stage_norm))
