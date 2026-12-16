"""Train from scratch. JSON config, deterministic packed train stream, isolated eval docs."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from model import Model, Config


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def route(model):
    if callable(getattr(model.ffn,"active",None)):
        return model.ffn.active().tolist()
    routes = getattr(getattr(model, "ffn", None), "routes", None)
    return routes.tolist() if torch.is_tensor(routes) else routes


def batch_at(train, step, b, t):
    size = b*t
    start = ((step-1)*size) % len(train)
    window = train[start:start+size+1]
    if window.numel() <= size:
        window = torch.cat((window, train[:size+1-window.numel()]))
    return window[:-1].view(b, t), window[1:].view(b, t)


def loss(model, x, y, amp, reduction="mean"):
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction=reduction)


def stats(total, count):
    return dict(nll_sum=total, n_tokens=count, ppl=math.exp(total/count))


@torch.no_grad()
def evaluate(model, root, split, b, t, device, amp, limit=0):
    model.eval()
    data = np.fromfile(root / (split+".bin"), dtype="<u2")
    offsets = np.fromfile(root / (split+".idx"), dtype="<i8")
    rows, ids, sizes = [], [], []
    for i, (a, z) in enumerate(zip(offsets, offsets[1:])):
        if limit and i >= limit:
            break
        for j in range(a, z-1, t):
            part = data[j:min(j+t+1, z)]
            rows.append(np.pad(part, (0, t+1-len(part))))
            ids.append(i)
            sizes.append(len(part)-1)
    data = torch.as_tensor(np.stack(rows), dtype=torch.long, device=device)
    losses = []
    for batch in data.split(b):
        losses.append(loss(model, batch[:, :-1], batch[:, 1:], amp, "none").view(-1, t))
    vals = torch.cat(losses).float().cpu().numpy()
    sums = np.bincount(ids, np.where(np.arange(t) < np.array(sizes)[:, None], vals, 0).sum(1, dtype=float))
    counts = np.bincount(ids, sizes)
    docs = [dict(id=i, nll_sum=float(s), n_tokens=int(n)) for i, (s,n) in enumerate(zip(sums, counts))]
    model.train()
    return dict(**stats(float(sums.sum()), int(counts.sum())), docs=docs)


def run(cfg, data, out, resume=False, test=False):
    out.mkdir(exist_ok=True, parents=True)
    device = cfg.get("device", "cuda")
    cuda = device.startswith("cuda")
    amp = cfg.get("bf16", cuda)
    sync = torch.cuda.synchronize if cuda else lambda: None
    seed, steps, b = cfg["seed"], cfg["steps"], cfg["batch"]
    t = cfg.get("seq", cfg["model"].get("seq", 256))
    meta = read(data/"data.json")
    digest = hashlib.sha256((data/"data.json").read_bytes()).hexdigest()
    wall = float(cfg.get("wall_s",0))
    if wall < 0 or (wall and (resume or cfg.get("evolution"))):
        raise ValueError("wall runs require uninterrupted training and a fixed schedule")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    mc = Config(**dict(cfg["model"], seed=seed))
    assert mc.vocab == meta["vocab"] and t <= mc.seq
    model = Model(mc).to(device)
    evo = None
    if cfg.get("evolution"):
        from evolution import Evolution
        evo = Evolution(model, steps, seed, **cfg["evolution"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9,0.95),
                            weight_decay=cfg.get("wd",0.1), fused=cuda)
    ckpt = out/"last.pt"
    log = out/("test.jsonl" if test else "metrics.jsonl")
    step, train_s = 0, 0.
    if resume or test:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert state["config"] == cfg and state["data_sha256"] == digest
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if evo is not None:
            evo.load_state_dict(state["evolution"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        step, train_s = state["step"], state["train_s"]
        if not test and "log_bytes" in state:
            # Preserve failed attempts separately. Only the successful trajectory
            # contributes to learning curves, even after an interrupted write.
            offset = state["log_bytes"]
            raw = log.read_bytes()
            if offset > len(raw):
                raise RuntimeError("journal shorter than checkpoint")
            if offset < len(raw):
                (out / f"discarded-{time.time_ns()}.log").write_bytes(raw[offset:])
                with log.open("r+b") as f:
                    f.truncate(offset)
        del state
    elif log.exists():
        raise FileExistsError(log)

    def emit(event, **values):
        row = dict(event=event, step=step, tokens=step*b*t, train_s=train_s, utc_epoch=time.time(), **values)
        with log.open("a", encoding="utf8") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(json.dumps({k:v for k,v in row.items() if k not in ("docs","trace")}), flush=True)

    if test:
        assert (train_s >= wall if wall else step == steps)
        if log.exists():
            raise FileExistsError(log)
        emit("test", **evaluate(model,data,"test",b,t,device,amp))
        return
    train = torch.as_tensor(np.fromfile(data/"train.bin", dtype="<u2").astype(np.int64), device=device)
    assert len(train) > b*t
    emit("resume" if resume else "start", config=cfg, data_sha256=digest, routes=route(model),
         budget=model.budget(t), graph=model.graph(), params=sum(p.numel() for p in model.parameters()), torch_version=str(torch.__version__),
         model_bytes=sum(p.numel()*p.element_size() for p in model.state_dict().values()))
    if evo is not None:
        evo.bind(train,b,t,amp)
    before_step = getattr(model.ffn,"before_step",None)
    warm = cfg.get("warmup", max(1, steps//20))
    log_every, eval_every = cfg.get("log_every",20), cfg.get("eval_every",steps)
    total = torch.zeros((),device=device)
    start_step = step
    sync()
    start = time.perf_counter()
    wall_start = start
    previous = 0.
    trace = []
    for step in range(step+1,2**31 if wall else steps+1):
        if wall:
            # XIII TIMED: schedule evaluated at the previous synchronized boundary.
            progress = train_s/wall
            lr = cfg["lr"] * (progress/.05 if progress <= .05 else
                               .55+.45*math.cos(math.pi*(progress-.05)/.95))
        else:
            progress = step/steps
            frac = max(0,step-warm)/max(1,steps-warm)
            lr = cfg["lr"] * (step/warm if step <= warm else .55+.45*math.cos(math.pi*frac))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        if evo is not None:
            evo.before_step(step)
        if before_step is not None:
            before_step(step,progress)
        x,y = batch_at(train,step,b,t)
        value = loss(model,x,y,amp)
        value.backward()
        total.add_(value.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip",1.0))
        opt.step()
        events = evo.after_step(step,opt) if evo is not None else []
        if wall:
            sync()
            previous,train_s = train_s,time.perf_counter()-wall_start
            trace.append((train_s,lr))
            if train_s < wall:
                continue
            validate = True
        else:
            validate = step % eval_every == 0 or step == steps
        if step == 1 or step % log_every == 0 or validate or events:
            sync()
            dt = train_s if wall else time.perf_counter()-start
            if not wall:
                train_s += dt
            n = (step-start_step)*b*t
            emit("train", **stats(total.item()*b*t,n), tokens_s=n/dt, lr=lr, grad_norm=norm.item(),
                 peak_alloc=torch.cuda.max_memory_allocated() if cuda else 0,
                 peak_reserved=torch.cuda.max_memory_reserved() if cuda else 0)
            if events:
                emit("evolution", events=events, routes=route(model))
            if validate:
                eval_start = time.perf_counter()
                result = evaluate(model,data,"dev",b,t,device,amp,cfg.get("dev_docs",0))
                if wall:
                    result.update(trace=trace,before_last_s=previous,overshoot_s=train_s-wall,
                                  repeated_targets=max(0,step*b*t-len(train)))
                emit("dev",eval_s=time.perf_counter()-eval_start,**result)
                if cfg.get("save",True):
                    tmp = out/"last.tmp"
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                                    config=cfg,train_s=train_s,data_sha256=digest,log_bytes=log.stat().st_size,
                                    evolution=evo.state_dict() if evo is not None else None,
                                    rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if cuda else None), tmp)
                    tmp.replace(ckpt)
            if wall and validate:
                break
            total.zero_()
            start_step = step
            sync()
            start = time.perf_counter()
    emit("end", wall_overrun_s=train_s-wall if wall else None,
         prior_step_s=previous if wall else None, mean_tokens_s=step*b*t/train_s, routes=route(model), graph=model.graph())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--test",action="store_true")
    args = p.parse_args()
    run(read(args.config), args.data, args.out, args.resume, args.test)
