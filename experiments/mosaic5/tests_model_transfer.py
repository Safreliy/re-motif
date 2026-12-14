"""CPU audit of trainer.adapt and codec using only synthetic pixels and weights.

Redirect explicit CUDA allocations to CPU. Keep the trainer's optimizer, forward,
controls, hard selection, updates and codec intact. No CIFAR or split files.
"""
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

import codec
from model import Mosaic
import model_controls
from model_window import RouteWindow
from queue_final import MATRIX, V_CONTROLS, build
import trainer


class CpuAllocations:
    def __getattr__(self, name):
        original = getattr(torch, name)
        if name not in ("empty", "randint"):
            return original

        def cpu(*args, **kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return original(*args, **kw)
        return cpu


def snapshot(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def changes(first, second):
    return {k for k in first.keys() | second.keys()
            if k not in first or k not in second or not torch.equal(first[k], second[k])}


def bank_check(model, mode):
    # Count independently from the physical fields, not from codec.budget().
    private = mode == "randomize"
    bank, task = codec.encode(model, private_taps=private)
    restored = codec.decode(bank, task)
    assert restored.hard_map() == model.hard_map()
    assert codec.encode(restored, private_taps=private) == (bank, task)
    assert not changes(snapshot(restored.head), snapshot(model.head))
    assert all(k.endswith("num_batches_tracked") for k in
               changes(snapshot(restored.bank), snapshot(model.bank)))
    torch.testing.assert_close(restored.kernels(), model.kernels(), atol=0, rtol=0)
    sizes = codec.budget(bank, task)
    floats = sum(t.numel() for t in model.bank.state_dict().values() if t.is_floating_point())
    personal = 32 * model.bank.taps.numel() if private else 0
    assert sizes.get("private_weights", 0) == personal
    assert sizes["weights"] + personal == 32 * floats
    assert sizes["head"] == 32 * sum(t.numel() for t in model.head.parameters())
    routes = model.routes[..., 0].numel() * (len(model.expansion) - 1).bit_length()
    assert sizes["routes"] == (routes + 7) // 8 * 8
    assert sizes["task"] == sizes["head"] + sizes["routes"] + personal + 168
    assert sizes["bank"] == sizes["defs"] + sizes["weights"] + 64
    for n in (1, 16, 100):
        assert sizes["total"][str(n)] == sizes["task"] + sizes["bank"] / (1 if mode == "free" else n)
    return {k: sizes[k] for k in ("weights", "head", "routes", "bank", "task", "total")} | {
        "private_taps": personal, "private_bank": mode == "free"}


def run(source, job, x, y):
    mode = job["method"]
    start = snapshot(source.bank)
    first, stop, free = {}, {}, {}
    original_transfer = Mosaic.transfer
    original_free = model_controls.free
    original_after = RouteWindow.after
    seen = [0, 0]

    def observe(m, inputs):
        if not free:
            seen[0] += 1
            assert m.frozen and not m.bank.training
            assert not any(p.requires_grad for p in m.bank.parameters())
            changed = changes(start, m.bank.state_dict())
            assert changed == ({"taps"} if mode == "randomize" else set())
            if mode == "randomize":
                taps = m.bank.taps
                assert torch.equal(taps.sort(-1).values, start["taps"].sort(-1).values)
                first.setdefault("permuted", taps.clone())
                assert torch.equal(taps, first["permuted"])
        if stop:
            seen[1] += 1
            assert torch.equal(m.routes, stop["routes"])
            assert m.routes.grad is None and not m.routes.requires_grad
        if mode == "fixed":
            assert torch.equal(m.routes, first["routes"])

    def transfer(self, classes):
        m = original_transfer(self, classes)
        first.update(snapshot(m))
        first["handle"] = m.register_forward_pre_hook(observe)
        return m

    def freeze(self, m, step):
        original_after(self, m, step)
        if step == self.stop:
            stop.update(snapshot(m))

    def untie(m, *args, **kw):
        assert stop and not changes(start, m.bank.state_dict())
        assert torch.equal(m.routes, stop["routes"])
        assert changes(stop, m.state_dict()) == {"head.weight", "head.bias"}
        m = original_free(m, *args, **kw)
        free.update(snapshot(m))
        return m

    with patch.object(trainer, "torch", CpuAllocations()), patch.object(Mosaic, "cuda", lambda m: m), \
            patch.object(Mosaic, "transfer", transfer), patch.object(RouteWindow, "after", freeze), \
            patch.object(model_controls, "free", untie):
        _, m, log = trainer.adapt(job, x, y, 5, 603)
    first.pop("handle").remove()
    first.pop("permuted", None)
    end = snapshot(m)
    changed = changes(first, end)
    if mode == "discrete":
        assert changed == {"routes"} and log["immutable"]
        assert torch.all((m.routes == 0) | (m.routes == 1)) and torch.all(m.routes.sum(-1) == 1)
    elif mode == "fixed":
        assert changed == {"head.weight", "head.bias"}
    elif mode == "free":
        assert "bank.taps" not in end and "bank.leaf" in end
        updates = changes(free, end)
        assert updates == set(free) - {"routes"}
        assert all(int(end[k] - free[k]) == job["extra"] for k in updates if k.endswith("num_batches_tracked"))
    else:
        expected = {"routes", "head.weight", "head.bias"}
        if mode == "randomize":
            expected.add("bank.taps")
        assert changed == expected
        assert changes(stop, end) == {"head.weight", "head.bias"}
    if job.get("finish"):
        assert seen[1] == 41 + job.get("extra", 0)  # includes trainer's last eval probe
        assert torch.equal(m.routes, stop["routes"])
    return dict(method=mode, steps=job["steps"], extra=job.get("extra", 0),
                batch=128 if mode == "discrete" else job["batch"], checked_forwards=seen[0],
                checked_after_lock=seen[1], changed=sorted(changed),
                budget=bank_check(m, mode))


def test():
    torch.set_num_threads(2)
    torch.manual_seed(3321)
    x, y = torch.randn(10, 3, 32, 32), torch.arange(10) % 5
    outputs = []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = build(tmp, "confirm", 100, MATRIX)
        # The generator only builds dictionaries. No trainer.run or data reading.
        controls = build(tmp, "test", 100, V_CONTROLS)
        for job in [next(jobs) for _ in MATRIX] + [next(controls) for _ in V_CONTROLS]:
            config = dict(classes=5, tasks=10, spatial=job["spatial"], growth=job["growth"],
                          width=64, pyramid=True)
            m = Mosaic(**config)
            if m.growth:
                identity = list(range(9))
                m.set_defs([[[[0, identity, 1.], [1, identity, .25]]],
                            [[[2, identity, 1.], [16, identity, -.5]]]])
                with torch.no_grad():
                    m.routes[..., 0, :].zero_()
                    m.routes[..., 0, 17] = 1
            torch.save(trainer.pack(m, config), job["source"])
            job["batch"] = 4
            outputs.append(run(m, job, x, y))
            print(job["method"], "passed", file=__import__("sys").stderr, flush=True)
    print(json.dumps(dict(torch=torch.__version__,
                          adapt_sha=hashlib.sha256(inspect.getsource(trainer.adapt).encode()).hexdigest(),
                          results=outputs), indent=2))


if __name__ == "__main__":
    test()
