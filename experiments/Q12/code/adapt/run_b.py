"""One paired Q12-B job. Run from operator root with sibling scratch/q12a.py."""

from pathlib import Path
import argparse
import os
import json
import sys
import time
from time import perf_counter
import numpy as np
import torch
from torch.nn.functional import cross_entropy

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scratch")]
import q12a as a
from patch import CAP, PAD, HEADER, RANKS, Patch, fingerprint, require
from panels import (
    DOMAINS,
    WT,
    INDEX,
    tokenizer,
    domain,
    wt,
    separate,
    reference,
    filtered,
    training,
    sha,
)

ARMS = ("E_address", "E_lowrank", "L_address", "L_lowrank")
DEV = range(11991, 11995)
CONF = range(12001, 12013)


def payload(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require(path.read_bytes() == raw, "disk roundtrip")
    return sha(raw)


def sources():
    files = [HERE / f for f in ("run_b.py", "panels.py", "patch.py", "PROTOCOL.md")]
    files.append(Path(a.__file__))
    return {p.name: sha(p.read_bytes()) for p in files}


def load_pair(cfg, device):
    models, receipts = {}, {}
    for role, path in zip("EL", [cfg.early, cfg.late]):
        raw = path.with_suffix(".json").read_bytes()
        r = json.loads(raw)
        output = r["outputs"]["terminal"]
        require((r["arm"], r["seed"], r["device"]) == (role, cfg.seed, device), "role")
        require(r["seconds"] is None and r["data"]["index_sha256"] == WT, "WT")
        require(device == "cpu" or (r["steps"], r["batch"]) == (2048, 128), "schedule")
        require(
            output["name"] == path.name
            and path.stat().st_size == output["bytes"] == 5479167
            and sha(path.read_bytes()) == output["sha256"],
            "terminal",
        )
        net, bank, top = a.load_base(path, device)
        require(
            bank.kind == "private" and r["data"]["vocab_sha256"] == sha(top), "mount"
        )
        models[role] = (net, bank)
        receipts[role] = dict(
            receipt=sha(raw),
            base=output["sha256"],
            state=fingerprint(net, bank),
            order=[v["order_sha256"] for v in r["phases"]],
            data=r["data"],
        )
    for key in ("order", "data"):
        require(receipts["E"][key] == receipts["L"][key], key)
    require(receipts["E"]["base"] != receipts["L"]["base"], "identical roles")
    return models, receipts, top


def fit_panels(cfg):
    tok = tokenizer(cfg.tokenizer)
    train = {d: domain(cfg.domain, d, "train", tok) for d in DOMAINS}
    dev = domain(cfg.domain, cfg.profile, "dev", tok)
    separate(train[cfg.profile], dev)
    ref = reference(sum(train.values(), []) + wt(cfg.wt, "fit") + wt(cfg.wt, "dev"))
    docs, audit = filtered(dev, ref)
    return train[cfg.profile], docs, audit


@torch.no_grad()
def scores(net, w, panel):
    result = {}
    for g, n, c, total in a.evaluate(net, w, *panel):
        row = result.setdefault(g, [0, 0, 0.0])
        row[0] += n
        row[1] += c
        row[2] += total
    return result


def nll(groups):
    return sum(v[2] for v in groups.values()) / sum(v[0] for v in groups.values())


def now(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def run_cell(model, base, kind, seed, data, marks):
    net, bank = model
    device = data.device.type
    patch = Patch(bank, kind, base["base"], seed)
    probe = data[0, :1, :-1]
    with torch.no_grad():
        original = net(probe, bank())
        require(torch.equal(original, net(probe, patch())), "initial forward")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = now(device)
    params = [p for p in patch.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.0)
    snapshots, times, losses = [], [], []
    for batch in data:
        opt.zero_grad(set_to_none=True)
        logits = net(batch[:, :-1], patch())
        loss = cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        patch.project()
        snapshots.append(patch.snapshot())
        times.append(now(device) - start)
        losses.append(loss.detach())
    last = patch().detach()
    patch.enabled = False
    require(torch.equal(original, net(probe, patch())), "disabled forward")
    require(fingerprint(net, bank) == base["state"], "frozen base")
    require(
        set(params) == set(opt.state)
        and all(int(s["step"]) == len(data) for s in opt.state.values()),
        "Adam coverage",
    )

    def size(tensors):
        return sum(v.numel() * v.element_size() for v in tensors)

    return (
        snapshots,
        last,
        dict(
            train_s=times[-1],
            steps_s=times,
            train_nll_code=torch.stack(losses).tolist(),
            optimizer_bytes=size(v for s in opt.state.values() for v in s.values()),
            trainable_bytes=size(params),
            snapshot_bytes=size(snapshots),
            peak_allocated=torch.cuda.max_memory_allocated()
            if device == "cuda"
            else None,
            peak_reserved=torch.cuda.max_memory_reserved()
            if device == "cuda"
            else None,
            initial_disabled_and_frozen=True,
            marks=marks,
        ),
    )


def fit(cfg, record):
    device = "cpu" if cfg.cpu else "cuda"
    require(cfg.seed in DEV or cfg.seed in CONF, "seed")
    require(cfg.profile == "pg_ops" or cfg.seed in (12001, 12002), "secondary")
    steps, batch, marks = (3, 1, [1, 2, 3]) if cfg.cpu else (128, 16, [32, 64, 128])
    models, bases, top = load_pair(cfg, device)
    rows, docs, audit = fit_panels(cfg)
    array, stream = training(rows, top, cfg.seed, cfg.profile, steps, batch, a.encode)
    data = torch.tensor(array, device=device, dtype=torch.long)
    if cfg.cpu:
        docs = docs[:2]
    panel = a.panel(docs, top, device)
    dev = {k: scores(net, b(), panel) for k, (net, b) in models.items()}
    offset = cfg.seed % 4
    order = ARMS[offset:] + ARMS[:offset]
    result = dict(
        seed=cfg.seed,
        profile=cfg.profile,
        device=device,
        bases=bases,
        dev=dev,
        dev_filter=audit,
        domain_sha=INDEX,
        stream=stream,
        order=order,
        cells={},
        bytes=dict(
            total=CAP,
            header=HEADER.size,
            addresses=CAP - HEADER.size,
            factors=CAP - HEADER.size - PAD,
            pad=PAD,
            ranks=RANKS,
        ),
    )
    record(result)
    # Trigger lazy optimizer imports before measuring any arm. No model update.
    torch.optim.AdamW([torch.zeros(1, device=device, requires_grad=True)])
    states = {}
    for arm in order:
        role, kind = arm.split("_")
        snapshots, last, cell = run_cell(
            models[role], bases[role], kind, cfg.seed, data, marks
        )
        require(
            sha(data.cpu().numpy().astype("<i4").tobytes()) == stream["batch_sha"],
            "batch",
        )
        cell["batch_sha"] = stream["batch_sha"]
        result["cells"][arm] = cell
        states[arm] = (snapshots, last)
        record(dict(arm=arm, cell=cell))
    cap = min(c["train_s"] for c in result["cells"].values())
    gaps = []
    for arm, cell in result["cells"].items():
        role, kind = arm.split("_")
        net, bank = models[role]
        snapshots, last = states.pop(arm)
        patch = Patch(bank, kind, bases[role]["base"], cfg.seed)
        k = int(np.searchsorted(cell["steps_s"], cap, side="right"))
        gap = cap - (cell["steps_s"][k - 1] if k else 0.0)
        gaps.append(gap)
        cell.update(
            prefix=k,
            prefix_gap_s=gap,
            prefix_targets=k * batch * 128,
            prefix_raw_starts=int((array[:k, :, 1:] <= 447).sum()),
            prefix_sha=sha(array[:k].tobytes()),
            checkpoints={},
            files={},
        )
        for step in sorted(set(marks + [k])):
            raw = (
                patch.encode(snapshots[step - 1])
                if step
                else Patch(bank, kind, bases[role]["base"], cfg.seed).encode()
            )
            patch.restore(raw)
            w = patch().detach()
            if step == steps:
                require(torch.equal(last, w), "terminal deployment")
            groups = scores(net, w, panel)
            cell["checkpoints"][str(step)] = dict(
                dev=groups,
                nll=nll(groups),
                sha=sha(raw),
                changed_ids=int((patch.ids != bank.ids).sum())
                if kind == "address"
                else None,
            )
        best = min(marks, key=lambda s: cell["checkpoints"][str(s)]["nll"])
        cell["steps"] = dict(terminal=steps, dev=best, time=k)
        for step in sorted(set(cell["steps"].values())):
            if cfg.seed in DEV and not cfg.cpu:
                continue
            raw = (
                patch.encode(snapshots[step - 1])
                if step
                else Patch(bank, kind, bases[role]["base"], cfg.seed).encode()
            )
            path = cfg.out / f"{arm}-{step}.bin"
            digest = write(path, raw)
            require(digest == cell["checkpoints"][str(step)]["sha"], "patch SHA")
            patch.restore(path.read_bytes())
            cell["files"][str(step)] = dict(
                name=path.name, bytes=path.stat().st_size, sha=digest
            )
        record(dict(exported=arm, cell=cell))
    result.update(
        time_cap_s=cap, spread_s=max(gaps), time_valid=max(gaps) <= cap * 0.05
    )
    return result


def execute(cfg, worker):
    cfg.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    meta = dict(
        start_ns=time.time_ns(),
        argv=sys.argv[1:],
        sources=sources(),
        torch=torch.__version__,
        numpy=np.__version__,
        python=sys.version,
    )
    with (cfg.out / "events.jsonl").open("xb") as events:

        def record(obj):
            events.write(payload(obj) + b"\n")
            events.flush()
            os.fsync(events.fileno())

        record(meta)
        try:
            torch.set_num_threads(2)
            torch.set_float32_matmul_precision("highest")
            result = worker(cfg, record)
            result.update(meta, wall_s=perf_counter() - start, end_ns=time.time_ns())
            digest = write(cfg.out / "result.json", payload(result))
            record(dict(exit=0, sha=digest, end_ns=time.time_ns()))
            print(digest, flush=True)
        except BaseException as exc:
            record(dict(exit=1, error=type(exc).__name__, end_ns=time.time_ns()))
            raise


def inputs(parser):
    for name in ("domain", "wt", "tokenizer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["fit"])
    inputs(p)
    p.add_argument("--early", type=Path, required=True)
    p.add_argument("--late", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--profile", choices=DOMAINS, default="pg_ops")
    p.add_argument("--cpu", action="store_true")
    execute(p.parse_args(), fit)
