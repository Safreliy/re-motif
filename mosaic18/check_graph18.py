"""Run before deploying replay, fixed thresholds, all trainable tensors."""
import json
import torch
from .accelerate18 import TrainGraph, backward

# Relative L2 over concatenated tensors. Weight error measured on updates.
LIMITS = {
    "fp32": dict(output=1e-5, loss=1e-5, grad=1e-4, update=.002, drift=.02),
    "bf16": dict(output=.001, loss=.001, grad=.01, update=.03, drift=.05),
}


def relative(xs, ys):
    def squares(x):
        return x.float().square().sum()
    n, d = [], []
    for x, y in zip(xs, ys, strict=True):
        n.append(squares(x.float() - y.float()))
        d.append(squares(x))
    return (torch.stack(n).sum() / torch.stack(d).sum().clamp_min(1e-24)).sqrt().item()


def validate(factory, batches, amp, optimizer, graph_cls=TrainGraph, views=False):
    ref, fast = factory(), factory()
    fast.load_state_dict(ref.state_dict())
    if views:
        assert hasattr(fast.ffn, "use_views")
        fast.ffn.use_views = True
    models = ref, fast
    opts = [optimizer(m) for m in models]
    initial = [p.detach().clone() for p in ref.parameters()]
    limits = LIMITS["bf16" if amp else "fp32"]
    graph = graph_cls(fast, *batches[0], amp=amp, keep_logits=True)
    rows = []
    for i, (x, y) in enumerate(batches):
        baseline, logits = backward(ref, x, y, amp)
        loss = graph(x, y)
        row = dict(step=i+1, eager=baseline.item(), replay=loss.item(),
                   loss=relative([baseline], [loss]))
        if i == 0:
            row["output"] = relative([logits], [graph.logits])
            row["grad"] = relative(*([p.grad for p in m.parameters()] for m in models))
        del logits
        for m, opt in zip(models, opts):
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
        if i == 0 or i == len(batches)-1:
            def delta(m):
                return (p.detach()-p0 for p, p0 in zip(m.parameters(), initial))
            row["update" if not i else "drift"] = relative(delta(ref), delta(fast))
        rows.append(row)
    passed = all(v <= limits[k] for r in rows for k, v in r.items() if k in limits)
    return dict(passed=passed, limits=limits, prepare_s=graph.prepare_s, rows=rows)
