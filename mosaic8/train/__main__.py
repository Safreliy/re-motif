"""Train on query prefixes and a frozen index. No test split is read."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from .adapter import Suffix, METHODS
from .maps import apply_map, restore_model, REVISION, FORMAT
from .pairs import read, mine, objective, subset, schedule, english_targets


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def load_model(path, device):
    dtype = torch.float16 if device == "cuda" else torch.float32
    return AutoModel.from_pretrained(path, local_files_only=True, weights_only=True,
                                     attn_implementation="sdpa", dtype=dtype
                                     ).eval().requires_grad_(False).to(device)


def mask4d(mask, dtype):
    return (1 - mask.to(dtype)[:, None, None, :]) * torch.finfo(dtype).min


@torch.no_grad()
def prepare_extra(model, tokenizer, queries, args):
    """Nonstandard training splits bypass any precomputed query files."""
    device = next(model.parameters()).device
    vectors, hidden, masks = [], [], []
    for j in range(0, len(queries), args.batch):
        chunk = queries[j:j+args.batch]
        tokens = tokenizer([q["text"] for q in chunk], padding="max_length",
                           max_length=96, truncation=True, return_tensors="pt").to(device)
        output = model(**tokens, output_hidden_states=True)
        vectors.append(F.normalize(output.last_hidden_state[:, 0].float()))
        hidden.append(output.hidden_states[-args.depth-1])
        masks.append(tokens["attention_mask"])
    return torch.cat(vectors), torch.cat(hidden), torch.cat(masks)


def select_train(source, args):
    if args.train_split != "train" and args.domain != "pg":
        raise ValueError("FiQA requires the official train split")
    path = source / (args.train_split + ".jsonl")
    train = read(path)
    files = [path]
    if args.sources:
        path = source / (args.train_split + ".sources.jsonl")
        files.append(path)
        by_id = {r["id"]: r["source"] for r in read(path)}
        keep = set(args.sources.split(","))
        train = [q for q in train if by_id[q["id"]] in keep]
    if not train:
        raise ValueError("empty training set")
    return train, files


@torch.no_grad()
def encode(model, tokenizer, queries, batch=64, length=96):
    device = next(model.parameters()).device
    ids = sorted(range(len(queries)), key=lambda i: len(queries[i]["text"]))
    buf = []
    for j in range(0, len(ids), batch):
        items = [queries[i]["text"] for i in ids[j:j+batch]]
        tokens = tokenizer(items, padding=True, max_length=length, truncation=True,
                           return_tensors="pt").to(device)
        buf.append(F.normalize(model(**tokens).last_hidden_state[:, 0].float()).cpu())
    return torch.cat(buf)[np.argsort(ids)].numpy()


@torch.no_grad()
def prefix(model, path, take, args, teacher):
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    raw = torch.load(path, map_location="cpu", weights_only=True)
    m = raw["attention_mask"][take].to(dev)
    start = len(model.encoder.layer) - args.depth
    recache = bool(args.parent or getattr(args, "compact", None)) or start < args.prefix
    if recache:
        tokens = raw["input_ids"][take].long().to(dev)
        x = torch.empty((*tokens.shape,model.config.hidden_size),device=dev,dtype=dtype)
    else:
        x = raw["hidden"][take].to(device=dev, dtype=dtype)
    del raw
    for j in range(0, len(x), args.batch):
        a = model.embeddings(input_ids=tokens[j:j+args.batch]) if recache else x[j:j+args.batch]
        mask = mask4d(m[j:j+args.batch], dtype)
        for layer in model.encoder.layer[0 if recache else args.prefix:start]:
            a = layer(a, attention_mask=mask)[0]
        x[j:j+args.batch].copy_(a)
    sample = min(args.batch, len(x))
    y = x[:sample]
    for layer in model.encoder.layer[start:]:
        y = layer(y, attention_mask=mask4d(m[:sample], dtype))[0]
    match = F.cosine_similarity(y[:, 0].float(), teacher[:sample])
    if not (args.parent or getattr(args, "compact", None)) and not bool((match > .99).all()):
        raise ValueError(f"wrong prefix/model/order, cosine min={match.min().item()}")
    return x, m, float(match.min())


def fit(model, method, args, seed, data, batches, membership=None):
    x, m, teacher, index, candidates, positive, pages = data
    torch.manual_seed(seed)
    student = Suffix(model, args.depth, method, args.width, args.changes, args.rank)
    if membership is not None:
        student.assign(membership)
    rates = {"priority": .01, "gain": .025, "scale": .025, "shift": .004,
             "pre": .025, "post": .025}
    groups = {}
    for name, param in student.mods.named_parameters():
        if param.requires_grad:
            lr = rates.get(name.split(".")[-1], .0015)
            groups.setdefault(lr, []).append(param)
    n = sum(v.numel() for g in groups.values() for v in g)
    logs = []
    start = sync()
    if groups:
        opt = torch.optim.AdamW([dict(params=g, lr=r * args.lr) for r, g in groups.items()],
                                weight_decay=0., fused=x.is_cuda)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(batches))
        for rows, length in batches:
            opt.zero_grad(set_to_none=True)
            ids = torch.as_tensor(rows, device=x.device)
            y = student(x[ids, :length], mask4d(m[ids, :length], x.dtype))
            loss, log = objective(y, teacher[ids], index, candidates[ids], positive[ids],
                                  args.kd, args.anchor, args.temp, args.objective, pages,
                                  args.supervised)
            (loss * 32.).backward()
            torch.nn.utils.clip_grad_norm_(student.mods.parameters(), 32.)
            opt.step()
            sched.step()
            logs.append(log)
    elapsed = sync() - start
    trace = torch.stack(logs).cpu().tolist() if logs else []
    if trace and not np.isfinite(trace).all():
        raise FloatingPointError(method)
    spec = student.export(args.domain, seed)
    return spec, dict(method=method, seed=seed, train_seconds=elapsed, n_trainable=n,
                      train_steps=len(trace), trace=trace, lr_groups=list(groups))


def main(args):
    from mosaic8.search.evaluate import evaluate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) / args.domain
    source = Path(args.data) / args.domain
    docs = read(source / "docs.jsonl")
    train, train_files = select_train(source, args)
    dev = read(source / "dev.jsonl")
    eligible = [j for j,q in enumerate(train) if not args.language or q["lang"]==args.language]
    take = [eligible[i] for i in subset(len(eligible), args.limit, args.subset_seed)]
    if not take:
        raise ValueError("empty training language subset")
    queries = [train[i] for i in take]
    device = args.device
    model = load_model(args.model, device)
    if args.parent:
        parent = json.loads(Path(args.parent).read_text(encoding="utf-8"))
        parent_spec = dict(format=FORMAT, revision=REVISION, layers={},
                           parent=dict(routes=torch.tensor(parent["routes"],dtype=torch.int16),
                                       sha256=sha(Path(args.parent))))
        if "gains" in parent:
            parent_spec["parent"]["gains"] = torch.tensor(parent["gains"]).float()
        apply_map(model, parent_spec)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.compact:
        from mosaic8.inference.artifact import load_compact
        if args.parent:
            raise ValueError("choose one base bank")
        train_files.append(Path(args.compact))
        if args.train_split != "train" or args.sources:
            original_teacher = prepare_extra(model,tokenizer,queries,args)[0]
        model = load_compact(model, args.compact).eval().requires_grad_(False)
        if any(layer.intermediate.dense.out_features != model.config.intermediate_size
               for layer in model.encoder.layer[-args.depth:]):
            raise ValueError("D and train suffix must have disjoint modified layers")
    doc_path = cache / "docs.npy"
    matrix = np.load(doc_path)
    assert len(matrix) == len(docs)
    index = torch.from_numpy(matrix).to(device)
    start = sync()
    if args.train_split == "train" and not args.sources:
        teacher = torch.from_numpy(np.load(cache / "train.npy")[take]).to(device)
        x, m, check = prefix(model, cache / "train.pt", take, args, teacher)
        train_files += [cache / "train.npy", cache / "train.pt"]
    else:
        if args.parent:
            raise ValueError("B training requires the original teacher cache")
        teacher, x, m = prepare_extra(model, tokenizer, queries, args)
        if args.compact:
            teacher = original_teacher
        check = None
    c, p = mine(queries, docs, teacher, index, args.negatives, out / "pairs.jsonl")
    if args.english_target:
        if args.domain != "pg":
            raise ValueError("paired PG train only")
        teacher = english_targets(queries,teacher)
    ids = {}
    pages = torch.tensor([ids.setdefault(doc["page"],len(ids)) for doc in docs],device=device)
    files = train_files + [source / (k + ".jsonl") for k in ("dev", "docs")]
    files += [doc_path, out / "pairs.jsonl"]
    memberships = {}
    for f in (args.groups or "contiguous").split(","):
        if f == "contiguous":
            memberships[f] = None
        else:
            files.append(Path(f))
            memberships[Path(f).stem] = torch.load(f, weights_only=True, map_location="cpu")
    info = dict(args=vars(args), revision=REVISION, n_train=len(take), n_docs=len(docs),
                n_dev=len(dev), prefix_min_cos=check, prep_seconds=sync()-start,
                sha256={str(f): sha(f) for f in files},
                code={f.name: sha(f) for f in Path(__file__).parent.glob("*.py")},
                torch=str(torch.__version__), runs={})
    print("train", args.domain, len(take), "dev", len(dev), "prefix cos", check, flush=True)
    for seed in map(int, args.seeds.split(",")):
        batches = schedule(m.sum(1).tolist(), args.batch, args.steps, seed)
        save_json(out / f"schedule.{seed}.json", batches)
        for (group, membership), method in itertools.product(memberships.items(), args.methods.split(",")):
            name = f"{method}.{seed}" if len(memberships)==1 else f"{method}_{group}.{seed}"
            path = out / (name + ".pt")
            spec, metrics = fit(model, method, args, seed, (x,m,teacher,index,c,p,pages), batches,
                                membership)
            metrics["grouping"] = group
            if args.compact:
                spec["trained_compact_sha256"] = info["sha256"][str(Path(args.compact))]
            if args.parent:
                spec["parent"] = parent_spec["parent"]
            temp = path.with_suffix(".part")
            torch.save(spec, temp, _use_new_zipfile_serialization=False)
            temp.replace(path)
            start = sync()
            apply_map(model, path)
            q = encode(model, tokenizer, dev)
            restore_model(model)
            if args.parent:
                apply_map(model, parent_spec)
            metrics.update(map_sha256=sha(path), map_bytes=path.stat().st_size,
                           dev_encode_seconds=sync()-start)
            metrics["dev"] = evaluate(docs, dev, matrix, q, out / (name + ".dev.jsonl"))
            np.save(out / (name + ".dev.npy"), q)
            info["runs"][name] = metrics
            save_json(out / "summary.json", info)
            print(name, metrics["dev"], "s", round(metrics["train_seconds"],3),
                  "bytes", metrics["map_bytes"], flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", required=True, choices=("pg", "fiqa"))
    p.add_argument("--train_split", choices=("train", "train2"), default="train")
    p.add_argument("--sources", help="PG train2 source subset, e.g. manual,dba")
    p.add_argument("--language",choices=("ru","en"),help="language-matched auxiliary experiment")
    p.add_argument("--english_target",action="store_true",help="distill PG RU to its train EN pair")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="../bge-m3")
    p.add_argument("--cache", default="cache")
    p.add_argument("--parent", help="JSON with contiguous group routes (B), recache all prefix layers")
    p.add_argument("--compact", help="D artifact, recache pruned prefix and train against original teacher")
    p.add_argument("--groups", help="comma-separated labels files or contiguous")
    p.add_argument("--data", default="data")
    p.add_argument("--methods", default="address,gain,both,private,lora,random,shift,block,independent,scale,random_gain")
    p.add_argument("--seeds", default="81")
    p.add_argument("--device", default="cuda")
    p.add_argument("--objective", choices=("ce","batch","hybrid","smooth"), default="ce")
    for name, default in dict(batch=32, steps=64, limit=0, subset_seed=808, depth=2,
                              prefix=20, changes=2, width=64, negatives=24, rank=4,
                              kd=.2, anchor=1., temp=.025, lr=1., supervised=1.).items():
        p.add_argument("--" + name, type=type(default), default=default)
    args = p.parse_args(argv)
    if set(args.methods.split(",")) - set(METHODS):
        p.error(f"unknown method, expected {METHODS}")
    return args


if __name__ == "__main__":
    main(parse())
