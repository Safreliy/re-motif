"""Run with python experiments/mosaic5/tests_model.py from the repository root."""
import json

import torch

from growth import grow, mutate
from model import BASE, Mosaic
from reference import reference


def check_reference(spatial=True, tasks=1):
    m = Mosaic(width=8, growth=True, spatial=spatial, tasks=tasks).double().eval()
    m.set_defs([mutate(1, 2, 2, 2), mutate(BASE, 3, 3, 1), mutate(BASE + 1, BASE + 2, 5, 2)])
    with torch.no_grad():
        m.routes.normal_()
    x = torch.randn(tasks, 2, 3, 32, 32, dtype=torch.float64).squeeze(0).requires_grad_()
    y = m(x)
    obj = torch.randn_like(y)
    targets = [x] + list(m.bank.parameters()) + list(m.head.parameters())
    grads = torch.autograd.grad((obj * y).sum(), targets)
    oracle = reference(m, x)
    expected = torch.autograd.grad((obj * oracle).sum(), targets)
    errors = [(a - b).abs().max().item() for a, b in zip([y] + list(grads), [oracle] + list(expected))]
    assert max(errors) < 1e-10, errors
    clones = []
    out = reference(m, x, copies=clones)
    clone_grads = torch.autograd.grad((obj * out).sum(), [leaf for _, leaf in clones])
    summed = torch.zeros_like(m.bank.taps)
    for (i, _), grad in zip(clones, clone_grads):
        summed[i] += grad
    assert len(clones) > BASE
    tied = (summed - grads[1]).abs().max().item()
    assert tied < 1e-10, tied
    with torch.no_grad():
        eps = 1e-5
        direction = torch.randn_like(summed)
        base = m.bank.taps.clone()
        m.bank.taps.copy_(base + eps * direction)
        hi = (m(x) * obj).sum()
        m.bank.taps.copy_(base - eps * direction)
        lo = (m(x) * obj).sum()
        m.bank.taps.copy_(base)
        diff = ((hi - lo) / (2 * eps) - (direction * summed).sum()).abs().item()
        assert diff < 1e-6, diff
    m2 = Mosaic(width=8, growth=True, spatial=spatial, tasks=tasks).double().eval()
    m2.load_state_dict(m.state_dict())
    m2.set_map(json.loads(json.dumps(m.hard_map())))
    assert torch.equal(y, m2(x))
    return dict(spatial=spatial, tasks=tasks, logits=errors[0], gradients=max(errors[1:]),
                tied=tied, finite_difference=diff)


def check_source(growth, mode):
    model = Mosaic(width=16, tasks=10, growth=growth)
    x = torch.randn(10, 4, 3, 32, 32)
    y = torch.randint(5, (10, 4))
    model(x).square().sum().backward()
    assert model.routes.grad.abs().sum() > 0
    logs = []
    for generation in (1, 2):
        log = grow(model, x, y, generation, mode=mode)
        assert log["after"]["ce"] <= log["before"]["ce"]
        assert all(t["gain"] > 0 for t in log["trials"] if t["accepted"])
        assert model.training
        logs.append(log)
    json.dumps(logs, allow_nan=False)
    task = model.transfer(5)
    assert not task.bank.training and task.training
    assert not any(p.requires_grad for p in task.bank.parameters())
    original = {k: v.clone() for k, v in task.bank.state_dict().items()}
    task(x[0]).sum().backward()
    assert all(torch.equal(task.bank.state_dict()[k], v) for k, v in original.items())
    return dict(mode=mode, growth=growth, accepted=[l["accepted"] for l in logs])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(57)
    tests = dict(torch=torch.__version__,
                 reference=[check_reference(s, t) for s in (True, False) for t in (1, 3)],
                 source=[check_source(g, mode) for g in (True, False) for mode in ("frequency", "removal")])
    print(json.dumps(tests, indent=2))
