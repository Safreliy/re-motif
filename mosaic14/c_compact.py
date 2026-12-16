"""Optional snapshot of unique active stages. Training and existing benchmarks unchanged."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .adaptive import Stage
    from .hierarchy import normalize
    from .model import Config, Model
else:
    from adaptive import Stage
    from hierarchy import normalize
    from model import Config, Model


class Compact(nn.Module):
    """Intern equal ordered stage addresses once, resolve indices on the host."""
    def __init__(self, source):
        super().__init__()
        self.stage_norm = source.stage_norm
        route = source.active()
        addresses = {}
        schedule = []
        self.stages = nn.ModuleList()
        for row, ids in zip(route, route.tolist()):
            for part, key in zip(row.split([1, 2]), ((ids[0],), tuple(ids[1:]))):
                if key not in addresses:
                    addresses[key] = len(self.stages)
                    self.stages.append(Stage(source.bank, part))
                schedule.append(addresses[key])
        self.register_buffer("schedule", torch.tensor(schedule, device=route.device))
        self._indices = tuple(schedule)
        self.eval()

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._indices = tuple(self.schedule.tolist())

    def forward(self, x, layer):
        first, second = self._indices[2*layer:2*layer+2]
        y = self.stages[first](x)
        z = (nn.functional.layer_norm(x+y, (x.shape[-1],), eps=1e-6)
             if self.stage_norm == 'layer' else normalize(x+y))
        return self.stages[second](z)


@torch.no_grad()
def check(model, amp):
    model.eval()
    source = model.ffn
    dev = source.bank.up.device
    compact = Compact(source)
    report = dict(graph=source.graph(), device=str(dev), amp=amp,
                  schedule=compact.schedule.tolist(),
                  compact_bytes=sum(t.nbytes for t in compact.buffers()),
                  packed_bytes=sum(t.nbytes for t in source.pack().buffers()),
                  indexed_bytes=sum(t.nbytes for t in source.state_dict().values()),
                  cases=[])
    for b,t in ((1,1),(16,1),(1,model.cfg.seq),(16,model.cfg.seq)):
        ids = torch.randint(model.cfg.vocab, (b,t), device=dev)
        with torch.autocast(dev.type, enabled=amp, dtype=torch.bfloat16):
            expected = model(ids)
            try:
                model.ffn = compact
                actual = model(ids)
            finally:
                model.ffn = source
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        report["cases"].append(dict(batch=b, seq=t, max_abs=float((expected-actual).abs().max())))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = state["config"]
    torch.manual_seed(cfg["seed"])
    net = Model(Config(**dict(cfg["model"], seed=cfg["seed"])))
    net.load_state_dict(state["model"])
    result = check(net.to(args.device), not args.fp32)
    result.update(seed=cfg["seed"], step=state["step"], torch=str(torch.__version__))
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
