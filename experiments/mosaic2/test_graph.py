"""Run as python -m experiments.mosaic2.test_graph."""

import torch
from experiments.mosaic2.motif import Mosaic


def test_legacy():
    from experiments.neural_mosaic.search import Mosaic as Legacy

    x = torch.randn(3, 11, 16, dtype=torch.double, requires_grad=True)
    new = Mosaic("B", 16, 4, 16, 3, "source", 13).double()
    old = Legacy("B", 16, 4, 16, 3, "source", 13).double()
    assert new.cost()["map_bits"] == 240
    for mode in ["ste", "soft", "hard"]:

        def output(model):
            y = model(x, 0.61, mode)
            args = [x, model.bank] + ([model.logits] if mode != "hard" else [])
            return [y] + list(torch.autograd.grad(y.square().sum(), args))

        for a, b in zip(output(new), output(old)):
            torch.testing.assert_close(a, b.reshape_as(a), atol=1e-11, rtol=1e-11)


NAMES = "A B C dilate bridge perm skip tri rect fork mix deep stages".split()


def validate(g):
    """Structural audit independent of the execution backend."""
    from collections import defaultdict, Counter

    w = g.width
    metrics = g.metrics()
    level = list(range(w))
    seen = []
    reached = [{i: 0} for i in range(w)]
    neighbors = defaultdict(set)
    offset = w
    for t, l in enumerate(g.layers):
        assert l["width_in"] == len(level)
        new = list(range(offset, offset + l["width_out"]))
        offset += len(new)
        inputs = defaultdict(set)
        outputs = defaultdict(set)
        pairs = defaultdict(list)
        incoming = defaultdict(set)
        nxt = [{} for _ in new]

        def connect(u, v, reach, j):
            assert 0 <= u < v
            neighbors[u].add(v)
            neighbors[v].add(u)
            for src, d in reach.items():
                nxt[j][src] = min(d + 1, nxt[j].get(src, 10**6))

        for i, j, e, pid in l["edges"]:
            assert 0 <= i < len(level) and 0 <= j < len(new)
            assert 0 <= pid < g.P
            inputs[pid].add(i)
            outputs[pid].add(j)
            incoming[j].add(pid)
            pairs[pid].append((i, j))
            seen.append(e)
            connect(level[i], new[j], reached[i], j)
        if l["skip"]:
            assert t >= 1
            for j, v in enumerate(new):
                connect(before[j], v, previous[j], j)
        assert set.union(*inputs.values()) == set(range(len(level)))
        assert set.union(*outputs.values()) == set(range(len(new)))
        assert all(nxt)
        for j, count in incoming.items():
            assert abs(l["scale"][j] ** 2 * (len(count) + l["skip"]) - 1) < 1e-12
        for pid, edges in pairs.items():
            assert sorted(edges) == sorted((i, j) for i in inputs[pid] for j in outputs[pid])
        if g.geometry == "mix":
            assert {len(edges) for edges in pairs.values()} == {4, 9}
        if g.geometry in ("bridge", "perm", "B"):
            expected = {i: (2 if i in (0, w - 1) else 4) for i in range(w)}
            assert Counter(i for i, j, e, p in l["edges"]) == expected
            assert Counter(j for i, j, e, p in l["edges"]) == expected
            if g.geometry == "bridge":
                assert (
                    0.1 <= sum(abs(i - j) > 1 for i, j, e, p in l["edges"]) / len(l["edges"]) <= 0.2
                )
        assert [len(r) for r in nxt] == metrics["coverage"][t]
        before, level = level, new
        previous, reached = reached, nxt
    assert sorted(seen) == list(range(g.E))
    assert len(level) == w and set.union(*(set(r) for r in reached)) == set(range(w))
    assert g.metrics()["shortest"] == [[row.get(i) for i in range(w)] for row in reached]
    if g.geometry in ("bridge", "perm", "B"):
        visited = {0}
        frontier = [0]
        while frontier:
            delta = neighbors[frontier.pop()] - visited
            visited.update(delta)
            frontier.extend(delta)
        assert len(visited) == offset


def test_paths():
    from experiments.mosaic2.graph import Graph

    for w, d in [(16, 4), (32, 4), (16, 8)]:
        for name in NAMES:
            for seed in (
                [1000, 1001, 1010, 1011, 1012, 1013, 1014] if name in ("bridge", "perm") else [0]
            ):
                g = Graph(name, w, d, layout_seed=seed)
                validate(g)
                if name == "B":
                    assert g.metrics()["shortest"] == [
                        [d if abs(i - j) <= d else None for i in range(w)] for j in range(w)
                    ]
        deep = Graph("deep", w, d)
        stages = Graph("stages", w, d)
        assert deep.S * 2 == stages.S and deep.E == stages.E
        assert deep.coefficients == stages.coefficients
        for a, b in zip(deep.layers, stages.layers):
            assert [e[:3] for e in a["edges"]] == [e[:3] for e in b["edges"]]


def scalar(model, x, tau, selection):
    """Interpret uncompiled blocks. No tensor graph indices or decoder."""
    import math
    from experiments.mosaic2.graph import layout

    cfg = model.config
    name, w, d = cfg["geometry"], cfg["width"], cfg["depth"]
    addr = cfg["address"]

    def distribution(z):
        s = torch.exp(z / tau)
        prob = s / s.sum(-1, keepdim=True)
        if selection == "soft":
            return prob
        arg = (z == z.amax(-1, keepdim=True)).to(x.dtype)
        return arg if selection == "hard" else (arg - prob).detach() + prob

    if model.mode != "independent":
        prob = distribution(model.logits)
        if addr == "patch":
            gate = distribution(model.routes)
    tasks = []
    for task, row in enumerate(x):
        states = [list(row.unbind(-1))]
        slot = coeff = edge = pid = 0
        table = {}
        slots = {}
        for t, (n, blocks) in enumerate(layout(name, w, d, cfg["layout_seed"])):
            total = [[] for _ in range(n)]
            for a, b, reuse, key in blocks:
                p, q = len(a), len(b)
                if key not in table:
                    table[key] = coeff
                    coeff += p * q
                if reuse is None:
                    start = slots[pid] = slot
                    pid += 1
                    slot += p * q if addr == "edge" else q if addr == "row" else 1
                else:
                    start = slots[reuse]
                for j, dst in enumerate(b):
                    terms = []
                    for i, src in enumerate(a):
                        if model.mode == "independent":
                            weight = model.weights[task, edge]
                        else:
                            column = table[key] + j * p + i
                            bank = model.bank[task if model.mode == "joint" else 0, :, column]
                            ix = start + (
                                j * p + i if addr == "edge" else j if addr == "row" else 0
                            )
                            weight = sum(bank[k] * prob[task, ix, k] for k in range(model.k))
                            if addr == "patch":
                                r, c = divmod(edge, 8)
                                patch = sum(
                                    bank[k] * prob[task, d * (w - 1) + r, k] for k in range(model.k)
                                )
                                weight = weight + gate[task, r, c] * (patch - weight)
                        terms.append(states[-1][src] * weight)
                        edge += 1
                    total[dst].append(sum(terms))
            if name == "skip" and t:
                for j in range(n):
                    total[j].append(states[-2][j])
            states.append([torch.tanh(sum(terms) / math.sqrt(len(terms))) for terms in total])
        assert edge == model.graph.E and coeff == model.graph.D
        tasks.append(torch.stack(states[-1], -1))
    return torch.stack(tasks)


def test_scalar():
    cases = [(name, "tile", "source") for name in NAMES]
    cases += [("B", a, "source") for a in ("row", "edge", "patch")]
    cases += [("mix", "edge", "joint"), ("dilate", "row", "independent"), ("B", "patch", "joint")]
    for name, addr, mode in cases:
        model = Mosaic(name, 8, 4, 3, 2, mode, 124, address=addr, map_seed=[47, 59]).double()
        x = torch.randn(2, 3, 8, dtype=torch.double, requires_grad=True)
        cotangent = torch.randn_like(x)
        for sel in ("hard", "soft", "ste"):

            def compute(fn):
                y = fn(model, x, 0.63, sel)
                params = [x] + list(model.parameters())
                grad = torch.autograd.grad((y * cotangent).sum(), params, allow_unused=True)
                return (y, *grad)

            expected = compute(scalar)
            actual = compute(lambda m, x, t, s: m(x, t, s))
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, atol=2e-11, rtol=2e-11)
        for task in range(2):
            out = model.export(task)
            if mode != "independent":
                g = out["graph"]
                weights = [
                    out["bank"][out["indices"][s]][c] for s, c in zip(g["slots"], g["coefficients"])
                ]
                assert weights == out["weights"]


def test_codec():
    from experiments.mosaic2.motif_codec import pack, unpack, run

    cases = [(name, "tile", 16) for name in NAMES]
    cases += [("B", "patch", 16), ("B", "edge", 2), ("B", "row", 256), ("dilate", "edge", 4)]
    for name, addr, k in cases:
        kw = dict(address=addr, layout_seed=1010, map_seed=[5, 7, 11])
        src = Mosaic(name, 16, 4, k, 3, "source", 14, **kw)
        for w, d in [(16, 4), (32, 4), (16, 8)]:
            m = Mosaic(name, w, d, k, 3, "transfer", 14, bank=src.bank, **kw)
            random = Mosaic(name, w, d, k, 3, "random", 24, **kw)
            assert not m.bank.requires_grad and torch.equal(m.bank, src.bank)
            assert torch.equal(m.indices(), random.indices())
            x = torch.randn(3, 7, w)
            y = m(x, selection="hard")
            torch.testing.assert_close(y, m(x, selection="ste"))
            blob = pack(m.config, m.bank[0], m.indices().tolist())
            cost = m.cost()
            assert len(blob) == 12 + (cost["bank_bits"] + 3 * cost["map_bits"] + 7) // 8
            _, bank, ids = unpack(blob)
            assert torch.equal(m.bank[0], bank) and torch.equal(ids, m.indices())
            torch.testing.assert_close(y, run(blob, x), atol=0, rtol=0)
            torch.testing.assert_close(-y, run(blob, -x), atol=0, rtol=0)
    for k, addr, bits in [
        (16, "tile", 240),
        (16, "row", 480),
        (16, "edge", 960),
        (16, "patch", 450),
    ]:
        m = Mosaic("B", 16, 4, k, 100, "random", 44, address=addr)
        assert m.cost()["map_bits"] == bits
        for n in [1, 16, 100]:
            blob = pack(m.config, m.bank[0], m.indices()[:n].tolist())
            assert len(blob) == 12 + 256 + (bits * n + 7) // 8
            assert torch.equal(m.indices()[:n], unpack(blob)[2])


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)
    test_legacy()
    print("B16 legacy outputs + gradients OK")
    test_paths()
    print("Graph structure + reachability OK")
    test_scalar()
    print("Uncompiled scalar outputs + gradients OK")
    test_codec()
    print("Frozen transfer + packed map roundtrip OK")
