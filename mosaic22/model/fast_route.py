"""B1 routing pilot for the existing packed expert groups."""
from contextlib import contextmanager, ExitStack
from time import perf_counter
from unittest.mock import patch
import torch


class B1Routing:
    def __init__(self, module):
        self.module = module
        self.original = module.forward
        self.lookup = [None] * module.count
        for group, bank in enumerate(module.groups):
            for slot, expert in enumerate(bank.ids.tolist()):
                if self.lookup[expert] is not None:
                    raise ValueError("Expert stored in more than one packed group")
                self.lookup[expert] = group, slot

    def __call__(self, x, ids, p):
        if len(x) != 1 or ids.ndim != 2 or ids.shape[0] != 1:
            return self.original(x, ids, p)

        # One transfer for the eight expert IDs. Pick only resident groups and
        # only routed experts, and accumulate in exactly the baseline ID order.
        routes = ids[0].tolist()
        ordered = sorted(range(len(routes)), key=routes.__getitem__)
        groups = {}
        for destination, route_pos in enumerate(ordered):
            info = self.lookup[routes[route_pos]]
            if info is not None:
                group, local = info
                groups.setdefault(group, []).append((destination, route_pos, local))

        values = x.new_zeros(len(routes), x.shape[-1])
        for group, entries in groups.items():
            dest, slots, local = torch.tensor(entries, device=x.device, dtype=torch.long).T
            inputs = x.unsqueeze(0).expand(len(entries), -1, -1)
            output = self.module.groups[group].evaluate(local, inputs)[:, 0]
            values[dest] = output * p[0, slots, None].to(x.dtype)
        return sum(values.unbind()).unsqueeze(0)


@contextmanager
def install(model):
    with ExitStack() as stack:
        for layer in model.layers:
            experts = layer.mlp.experts
            module = experts.dp if hasattr(experts, "dp") else experts
            if not (hasattr(module, "groups") and hasattr(module, "count")):
                raise ValueError("Unexpected packed experts")
            stack.enter_context(patch.object(module, "forward", B1Routing(module)))
        yield


@torch.inference_mode()
def microbench(module, samples, synchronize, repetitions=30):
    """Count exact value parity and compare ABBA latency on the same inputs."""
    if repetitions < 1:
        raise ValueError("Need at least one measured repetition")
    candidate = B1Routing(module)
    base = module.forward
    max_error = 0.0
    exact = 0
    times = {"target": [], "candidate": []}
    for x, ids, p in samples:
        y0, y1 = base(x, ids, p), candidate(x, ids, p)
        max_error = max(max_error, (y0.float() - y1.float()).abs().max().item())
        exact += int(torch.equal(y0, y1))
        synchronize()
        for _ in range(repetitions):
            for label, fn in (("target", base), ("candidate", candidate),
                              ("candidate", candidate), ("target", base)):
                start = perf_counter()
                fn(x, ids, p)
                synchronize()
                times[label].append(perf_counter() - start)
    return {"exact": exact, "samples": len(samples), "max_abs_delta": max_error, "per_arm_s": times}
