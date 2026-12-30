"""One-thread synthetic contract and byte checks. No model files or panels."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys

import torch

import q8
import mechanism as old
import mechanism9 as m


def verify_sources():
    root = Path(__file__).resolve().parent
    expected = json.loads((root / "portable.json").read_bytes())
    for name, sha in expected.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise ValueError("unexpected source contents: " + name)


def fixture(total, width):
    g, u = [(.02*torch.randn(total, width)).to(q8.BF) for _ in range(2)]
    d = (.02*torch.randn(width, total)).to(q8.BF)
    x = torch.randn(48, width).to(q8.BF)
    return (g, u, d), x


def mixed(weights, high):
    mask = torch.zeros((2, len(weights[0])), dtype=torch.bool)
    mask.view(-1)[torch.randperm(mask.numel())[:high]] = True
    def quant(w, m, b):
        low, top = [q8.quant(w, k) for k in (b, b+1)]
        return q8.Quant(*(torch.where(m[:, None], getattr(top, k), getattr(low, k))
                          for k in ("code", "offset", "scale")))
    return q8.Pair("mixed", mask, *(quant(w, m, 3+j)
                                    for j, (w, m) in enumerate(zip(weights, mask))))


def pack(agent, i=2):
    f = io.BytesIO()
    agent.write(f, i)
    return f.getvalue()


def roundtrip(agent, i=2):
    blob = pack(agent, i)
    f = io.BytesIO(blob)
    decoded = m.read(f, i, "cpu")
    assert not f.read() and len(blob) == agent.stats()[str(i)]["pair_bytes"]
    with torch.no_grad():
        assert all(torch.equal(a, b) for a, b in zip(decoded, agent.weights(i)))
    return blob


def refused(blob):
    try:
        m.read(io.BytesIO(blob), 2, "cpu")
    except (ValueError, struct.error):
        return
    raise AssertionError("invalid layer accepted")


def tiny():
    weights, x = fixture(256, 128)
    pair = mixed(weights, 48)
    h = {}
    for codec in m.DEPTHS:
        seen = {}
        for arm in tuple(a for a in m.ARMS if a not in m.BULK) + ("shared", "random_shared", "static"):
            reinvest = arm in seen
            seen[arm] = True
            cfg = dict(rows=64, arm=arm, seed=102, codec=codec,
                       placement="marked", reinvest=reinvest, fanout=4)
            agent = m.build(arm, {2: pair}, {2: weights}, {2: x}, cfg)
            layer = agent.layers["2"]
            s = agent.stats()["2"]
            assert s["trainable"] == sum(p.numel() for p in agent.parameters() if p.requires_grad)
            assert all(len(q.q.code) == 192 for q in layer.rest)
            blob = roundtrip(agent)
            if arm == "private":
                h[codec] = s
                base = agent.weights(2)
                refused(blob[:7])
                refused(blob[:-1])
                refused(blob[:4]+b"\x03"+blob[5:])
                addr = m.HEADER.size+256//4+256//8
                refused(blob[:addr]+bytes(4)+blob[addr+4:])
                selector = m.HEADER.size+256//4
                refused(blob[:selector]+bytes(32)+blob[addr:])
                for j in (0, 1):
                    assert all(torch.equal(v, w) for v, w in zip(
                        layer.ids[j], m.initial(weights[j][layer.selected], j,
                        x.float().square().mean(0)/x.float().square().mean()+.01, codec)[1]))
            private = h[codec]
            assert s["rows_sha256"] == private["rows_sha256"]
            if arm == "private_local":
                assert s["pair_bytes"] == private["pair_bytes"]
                assert s["trainable"] == private["trainable"] and s["local_bytes"] > 0
                assert all(o["axis_slots"] == s["clients"]*8 and o["axis_used"] > 0
                           for o in s["occupancy"])
            else:
                assert s["pair_bytes"] == private["pair_bytes"] - (s["clients"]-s["live"])*128 + s["local_bytes"]
            assert s["trainable"]+s["frozen_scalars"] == private["trainable"] + (
                s["pair_bytes"]-private["pair_bytes"])//2
            if arm in m.SHARED or arm == "steer_shared":
                assert s["shared"] > 0
                if arm != "adaptive":
                    assert s["fanout_histogram"] == [0, 0, 0, 0, 4]
                if arm == "shared":
                    if not reinvest:
                        shared = agent.weights(2)
                    else:
                        assert all(torch.equal(a, b) for a, b in zip(shared, agent.weights(2)))
                if arm == "static":
                    assert all(torch.equal(a, b) for a, b in zip(shared, agent.weights(2)))
                if arm == "adaptive" and s["grouping"]["specialist_splits"]:
                    assert s["grouping"]["trial_sse"] < s["grouping"]["grouped_sse"]
            else:
                assert s["shared"] == 0
            if arm == "frozen":
                assert all(torch.equal(a, b) for a, b in zip(base, agent.weights(2)))
            if arm == "refit":
                imp = x.float().square().mean(0)
                imp = imp/imp.mean()+.01
                def err(ws):
                    return sum(((a.float()-b.float()).square()*imp).sum() for a, b in zip(ws, weights))
                assert sum(s["changed_addresses"]) > 0 and err(agent.weights(2)) < err(base)
            opt = torch.optim.AdamW(agent.param_groups(), weight_decay=0.)
            loss = sum((a.float()-b.float()).square().sum() for a, b in zip(agent.weights(2), weights))
            loss.backward()
            assert all((p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0)
                       if p.requires_grad else p.grad is None for p in agent.parameters())
            opt.step()
            assert roundtrip(agent) != blob
            if layer.dynamic:
                assert all(g.abs().sum() > 0 for g in layer.gradients)
                original = [index[1].clone() for index in layer.ids]
                event = agent.event(1, opt)["2"]
                for j, g in enumerate(layer.gradients):
                    assert not g.any()
                    changed = int((original[j] != layer.ids[j][1]).sum())
                    assert 0 < changed == event[j]["n"] <= g.numel()//128
                    assert event[j]["linear_gain"] > 0
                # Reassignment must not mutate already published candidate stats.
                assert s["changed_addresses"] == [0, 0]
                assert sum(agent.stats()["2"]["changed_addresses"]) > 0
                after = roundtrip(agent)
                assert not any(r["n"] for r in agent.event(2, opt)["2"])
                assert after == roundtrip(agent)
    print("tiny", len(m.DEPTHS)*(len(m.ARMS)-len(m.BULK)+3), "OK")


def incidence():
    # Make a paid four-way owner with many repeated references per tile,
    # first disjoint across clients, then a single actually shared atom.
    w, x = fixture(128, 128)
    pair = mixed(w, 16)
    cfg = dict(rows=64, codec="vq_both", seed=317, placement="fixed")
    a = m.build("shared", {2: pair}, {2: w}, {2: x}, cfg)
    layer = a.layers["2"]
    for j in (0, 1):
        key = layer.ids[j][0]
        for slot in range(layer.live):
            clients, = torch.where(layer.owner == slot)
            key[clients] = torch.arange(4)[:, None]
        occ = layer.occupancy(j)
        assert occ["multi_client_refs"] == occ["multi_client_entries"] == 0
        assert occ["coarse_used"] == layer.n
        first, second, *_ = clients
        key[first, 0] = 1
        occ = layer.occupancy(j)
        assert occ["multi_client_entries"] == 1
        assert occ["multi_client_refs"] == 1+key.shape[1]
        assert occ["clients_using_shared_entries"] == 2
    layer.ledger = layer.inventory()
    assert layer.ledger["shared"] == 4*(1+key.shape[1])
    # A perturbation of this one primitive affects both clients in gate,
    # no other clients, and no up or mixed parameters.
    with torch.no_grad():
        g, u = a.weights(2)
        layer.coarse[slot, 0, 1, 0] += .25
        ng, nu = a.weights(2)
        assert torch.equal(u, nu) and torch.equal(g[layer.keep], ng[layer.keep])
        diff = (g != ng)[layer.selected].reshape(layer.n, -1)
        assert set(diff.any(1).nonzero().flatten().tolist()) == {int(first), int(second)}
        roundtrip(a)
    print("incidence OK")


def full():
    cfg = dict(rows=3072, seed=11, steps=8, codec="vq_low", placement="fixed")
    assert m.budget(cfg) == 0
    w, x = fixture(3072, 1024)
    import score9
    pair = mixed(w, 0)
    for arm, reinvest in (("private", False), ("private_local", False), ("shared", False), ("steer_shared", True)):
        a = m.build(arm, {2: pair}, {2: w}, {2: x}, dict(cfg, reinvest=reinvest))
        assert len(a.layers["2"].rest) == 0
        s = a.stats()["2"]
        assert s["represented"] == s["target"] == 2*3072*1024
        assert s["mixed_bytes"] == s["selector_bytes"] == s["mask_bytes"] == 0
        assert len(roundtrip(a)) == 3072*1024 + (87568 if arm == "shared" else 161296)
        opt, params, _, meta = score9.optimizer(a, dict(cfg, lr=.002, scale_lr=.002))
        score9.score.mods_for(a.weights, [2])[2](x, *w).float().square().sum().backward()
        opt.step()
        if a.layers["2"].dynamic:
            assert sum(r["n"] for r in a.event(1, opt)["2"]) > 0
        roundtrip(a)
        print("full", arm, s["pair_bytes"], s["trainable"], s["shared"])


def scale():
    weights, x = fixture(3072, 1024)
    for codec, rows in [("vq_both", 384), ("vq_mid", 768), ("vq_low", 1536)]:
        cfg = dict(rows=rows, seed=11, steps=8, codec=codec, placement="fixed", arm="private")
        cap = m.budget(cfg, 2)
        pair = mixed(weights, (cap-768)//128)
        args = ({2: pair}, {2: weights}, {2: x}, cfg)
        agent = m.build("private", *args)
        roundtrip(agent)
        if codec == "vq_both":
            assert cap == old.budget(cfg)
            original = old.build("A", *args)
            assert len(pack(original)) == len(pack(agent))
            assert all(torch.equal(a, b) for a, b in zip(original.weights(2), agent.weights(2)))
            assert all(torch.equal(a, b) for a, b in zip(
                m.read(io.BytesIO(pack(original)), 2, "cpu"), agent.weights(2)))
            assert sum(p.numel() for p in original.parameters()) == agent.stats()["2"]["trainable"]
        for arm in ("private", "shared", "random_shared", "static", "adaptive", "product"):
            a = m.build(arm, *args)
            blob = roundtrip(a)
            stats = a.stats()["2"]
            assert stats["rows_sha256"] == agent.stats()["2"]["rows_sha256"]
            print(codec, arm, json.dumps({k: stats[k] for k in ("pair_bytes", "trainable", "shared",
                  "represented", "high_rows", "live", "changed_addresses")}))
        # Poison all source buffers, including the old codes, after building.
        for q in (pair.gate, pair.up):
            q.code.fill_(255)
            q.offset.fill_(float("nan"))
            q.scale.fill_(float("nan"))
        saved = [w.clone() for w in weights]
        for w in weights:
            w.fill_(float("nan"))
        assert roundtrip(a) == blob
        weights = tuple(saved)


def abi():
    import score9
    weights, x = fixture(256, 128)
    pair = mixed(weights, 48)
    jobs = [
        dict(args=["score9.py", "--fit-only", "--model", "model.safetensors",
                   "--out", "synthetic", "--seed", "102", "--steps", "8",
                   "--checkpoints", "0,8", "--codec", "vq_mid", "--rows", "768",
                   "--lr", ".002", "--scale-lr", ".002", "--schedule", "cosine",
                   "--arms", "private,shared,random_shared,static"])
    ]
    for job in jobs:
        cfg = score9.options(job["args"][1:])
        assert cfg["fit_only"] and cfg["placement"] == "fixed"
        cfg.update(layers=[2], rows=64)
        for arm in cfg["arms"]:
            a = m.build(arm, {2: pair}, {2: weights}, {2: x}, cfg)
            opt, params, _, meta = score9.optimizer(a, cfg)
            layers, _, stats = score9.snapshot(a, arm, cfg, "cpu")
            assert sum(g["trainable"] for g in meta) == stats["2"]["trainable"]
            assert stats["2"]["mask_sha256"] == score9.hash_tensor(pair.mask.byte())
            mods = score9.score.mods_for(a.weights, [2])
            mods[2](x, *weights).float().square().sum().backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
            opt.step()
            assert score9.snapshot(a, arm, cfg, "cpu")[0] != layers
    print("score9 ABI OK")


def allocator():
    pairs, xs, weights = {}, {}, {}
    # Q8.optimize requires enough rows for 196608 bytes of mixed promotions.
    for i in (2, 4):
        weights[i], xs[i] = fixture(896, 1024)
        pairs[i] = mixed(weights[i], 144)
    for codec in m.DEPTHS:
        for policy in ("random", "gain", "global", "global_random"):
            cfg = dict(rows=160, seed=37, codec=codec, placement=policy)
            a = m.build("private", pairs, weights, xs, cfg)
            for i in pairs:
                roundtrip(a, i)
    print("allocator OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify_sources()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(44)
    tiny()
    incidence()
    if "--quick" not in sys.argv:
        scale()
        full()
    abi()
    if "--allocator" in sys.argv:
        allocator()
