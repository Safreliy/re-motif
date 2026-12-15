"""Score a sequence of domain maps on both fixed indexes, then restore BGE.

Run with the locked list of maps for a test evaluation. The default is dev.
Loads one clean local model. No test data is touched in development.
"""
import argparse
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from transformers import AutoTokenizer

from .__main__ import load_model, sha, encode, sync, save_json
from .maps import apply_map, restore_model, retained_bytes, REVISION
from .codec import decode_map
from .pairs import read


def slices(path):
    rows = read(path)
    out = {}
    for lang in sorted(set(r.get("lang") or "und" for r in rows)):
        group = [r for r in rows if (r.get("lang") or "und") == lang]
        out[lang] = dict(n=len(group))
        for k in ("ndcg10", "recall50"):
            if k in group[0]:
                out[lang][k] = float(np.mean([r[k] for r in group]))
    return out


def describe(path):
    spec = torch.load(path, map_location="cpu", weights_only=True)
    routes = {str(i): p["route"].tolist() for i, p in spec["layers"].items() if "route" in p}
    changed = {k:{str(j):addr for j,addr in enumerate(row)
                  if addr != int(k)*len(row)+j} for k,row in routes.items()}
    return dict(map_domain=spec["domain"], method=spec["method"], seed=spec["seed"],
                bits=spec.get("codec",{}).get("bits",16),
                parent_sha256=spec.get("parent", {}).get("sha256"),
                trained_compact_sha256=spec.get("trained_compact_sha256"),
                path=str(path), sha256=sha(path), bytes=path.stat().st_size,
                routes=routes, changed=changed, width=spec["width"])


def inputs(args):
    if getattr(args,"challenge",None):
        if args.split!="dev" or args.compact or args.batch!=64:
            raise ValueError("CE5r challenge uses dev, unmodified base, batch 64")
        seq = []
        for method in ("both","random_gain"):
            for seed in (81,82,83):
                pg,fiqa = [Path("ce")/(d+"5r")/f"{method}_contrast.{seed}.pt"
                           for d in ("pg","fiqa")]
                seq.extend((pg,fiqa,pg))
        return None,seq
    if not args.plan:
        paths = [Path(x) for x in args.maps]
        return None, [*paths,paths[0]]
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if plan["format"] != "ce.sequence.v1" or set(plan["sequence"]) != set(plan["paths"]):
        raise ValueError("incomplete evaluation plan")
    for path, entry in plan["paths"].items():
        f = Path(path)
        if sha(f) != entry["sha256"] or f.stat().st_size != entry["bytes"]:
            raise ValueError("changed map: "+path)
        spec = describe(f)
        if (spec["map_domain"],spec["method"],spec["seed"]) != (
                entry["domain"],entry["method"],entry["seed"]):
            raise ValueError("incorrect map label: "+path)
    return plan,[Path(x) for x in plan["sequence"]]


def run(args):
    from mosaic8.search.evaluate import evaluate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan, paths = inputs(args)
    if args.labeled and args.split != "test":
        raise ValueError("--labeled applies only to a released test split")
    model = load_model(args.model, args.device)
    if args.compact:
        from mosaic8.inference.artifact import load_compact
        model = load_compact(model, args.compact).eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    metadata = dict(revision=REVISION, split=args.split, index="fixed", args=vars(args),
                    code={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
                    data={}, runs={})
    sets = {}
    split_names = {d:args.split for d in ("pg","fiqa")}
    if getattr(args,"challenge",None):
        metadata["split"] = "challenge"
        split_names["pg"] = "challenge"
    metadata["domain_splits"] = split_names
    if plan:
        metadata["plan_sha256"] = sha(Path(args.plan))
    if args.compact:
        metadata["compact_sha256"] = sha(Path(args.compact))
    for domain in ("pg", "fiqa"):
        base = Path(args.data)/domain
        index = Path(args.cache)/domain/"docs.npy"
        docs = base/"docs.jsonl"
        queries = base/("test.labeled.jsonl" if args.labeled else args.split + ".jsonl")
        if split_names[domain]=="challenge":
            queries = Path(args.challenge)
        sets[domain] = (read(docs), read(queries), np.load(index))
        metadata["data"][domain] = {str(p): sha(p) for p in (index, docs, queries)}
        if plan:
            expected = plan["datasets"][domain]
            checks = [(index,"index"),(docs,"docs")]
            if args.split == "dev":
                checks.append((queries,"dev"))
            if any(metadata["data"][domain][str(f)] != expected[key] for f,key in checks):
                raise ValueError("changed index or data in "+domain)
    first = {}
    counts = Counter(paths)
    for step, path in enumerate([None, *paths, None]):
        spec = describe(path) if path else dict(map_domain="base", method="base", seed=0)
        spec["return_step"] = ("pg",path) in first
        if path:
            record = plan["paths"][path.as_posix()] if plan else {}
            roles = record.get("roles",[])
            role = ("primary" if "address" in roles else "control" if
                    set(roles).intersection({"control","lora"}) else "extra")
            spec.update(run=path.parent.as_posix(), stem=record.get("stem",path.name.rsplit(".",2)[0]),
                        variant=record.get("variant"),selection_role=record.get("selection_role"),
                        role=role, roles=roles, map_sha256=spec["sha256"],
                        grouping=record.get("group"))
        else:
            spec.update(role="base",roles=["base"],map_sha256=None)
        start = sync()
        if path:
            apply_map(model, path)
        else:
            restore_model(model)
        spec.update(switch_seconds=sync()-start, retained_bytes=retained_bytes(model), results={})
        tag = f"{step:02d}.{spec['method']}.{spec['seed']}.fixed.{spec['map_domain']}"
        for name, (docs, queries, index) in sets.items():
            stem = out / f"{name}.{split_names[name]}.{tag}"
            ranks = Path(str(stem)+".jsonl")
            start = sync()
            q = encode(model, tok, queries, batch=args.batch)
            seconds = sync()-start
            result = evaluate(docs, queries, index, q, ranks)
            result.update(by_lang=slices(ranks), seconds=seconds, ranks=ranks.name,
                          ranks_sha256=sha(ranks))
            if path and args.split=="dev" and name=="fiqa" and "expected_fiqa_dev_sha256" in record:
                result["matches_packing_run"] = result["ranks_sha256"] == record["expected_fiqa_dev_sha256"]
            np.save(str(stem)+".npy", q)
            result["embeddings_sha256"] = sha(Path(str(stem)+".npy"))
            key = (name, path)
            if key in first:
                prev, prev_ranks = first[key]
                result.update(return_equal=bool(np.array_equal(q, prev)),
                              return_max_abs=float(np.abs(q - prev).max()),
                              return_ranks_equal=prev_ranks == result["ranks_sha256"])
            elif path is None or counts[path] > 1:
                first[key] = (q, result["ranks_sha256"])
            spec["results"][name] = result
            print(name, tag, json.dumps(result), flush=True)
        metadata["runs"][tag] = spec
        save_json(out/"swap.json", metadata)
    if args.repeats:
        timings = {str(p):[] for p in paths}
        for _ in range(args.repeats):
            for path in counts:
                start = sync()
                apply_map(model,path)
                timings[str(path)].append((sync()-start)*1000)
        restore_model(model)
        metadata["warm_switch_ms"] = {
            k:dict(p50=float(np.median(t)),p95=float(np.percentile(t,95)),samples=t)
            for k,t in timings.items()}
        metadata["cpu_decode_ms"] = {}
        metadata["cpu_torch_threads"] = torch.get_num_threads()
        for path in counts:
            item = torch.load(path,map_location="cpu",weights_only=True)
            if "codec" in item:
                decode_map(item)
                times = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    decode_map(item)
                    times.append((time.perf_counter()-start)*1000)
                metadata["cpu_decode_ms"][str(path)] = dict(
                    p50=float(np.median(times)),p95=float(np.percentile(times,95)),samples=times)
        save_json(out/"swap.json", metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--maps", nargs="+", help="PG then FiQA, repeated as needed")
    g.add_argument("--plan", help="hash-bound sequence from mosaic8.train.plan")
    g.add_argument("--challenge",help="separate PG challenge JSONL, paired CE5r cycles only")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--labeled",action="store_true",help="use test.labeled.jsonl after unlock")
    p.add_argument("--model", default="../bge-m3")
    p.add_argument("--data", default="data")
    p.add_argument("--cache", default="cache")
    p.add_argument("--compact", help="evaluate after loading a D prefix")
    p.add_argument("--batch", default=64, type=int)
    p.add_argument("--repeats", default=0, type=int, help="extra timed cycles of warm swaps")
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
