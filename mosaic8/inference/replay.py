"""Evaluate preselected masks in a clean process. No fitting, mining or selection."""
import argparse
import json
import time
from pathlib import Path

import torch

from .artifact import REVISION, load_compact, sha256
from .benchmark import inventory
from .fast import fuse_qkv
from .quant import quantize
from .run import dump, fixed_eval, load


def verify(plan, root, data, cache):
    if plan["revision"] != REVISION:
        raise ValueError("Unknown model revision")
    paths, tags = {}, set()
    for variant in plan["variants"]:
        for item in variant["records"]:
            if item["tag"] in tags:
                raise ValueError(f"Duplicate tag {item['tag']}")
            tags.add(item["tag"])
            expected = {}
            for domain in variant["domains"]:
                checks = item["expected_dev"][domain]
                expected[data/domain/"docs.jsonl"] = checks["docs_sha256"]
                expected[cache/domain/"docs.npy"] = checks["index_sha256"]
                expected[data/domain/"dev.jsonl"] = checks["queries_sha256"]
            for key in ("mask", "map"):
                if key in item:
                    expected[root/item[key]] = item[key+"_sha256"]
            for path, digest in expected.items():
                if str(path) not in paths:
                    paths[str(path)] = sha256(path)
                if paths[str(path)] != digest:
                    raise ValueError(f"Input mismatch: {path}")
    return paths


@torch.no_grad()
def restore(item, model_path, root):
    model = load(model_path, getattr(torch, item["dtype"].split(".")[-1]))
    old_bias = None
    if item["overlay"]:
        old_bias = [m.output.dense.bias.detach().clone() for m in model.encoder.layer]
    adapter = root/item["map"] if "map" in item else None
    if adapter:
        from mosaic8.train import apply_map
        model = apply_map(model, str(adapter))
        if hasattr(model, "_m8_backup"):
            del model._m8_backup
    if "mask" in item:
        load_compact(model, root/item["mask"], adapter, old_bias)
    if item.get("int4"):
        quantize(model, 4, native=True)
    return fuse_qkv(model)


@torch.no_grad()
def main():
    import transformers
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=r"D:\MosaicVIII\bge-m3")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf8"))
    checked = verify(plan, args.root, args.data, args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.graph, args.stress, args.batch = True, False, 32
    results = dict(split=args.split, revision=REVISION, plan_sha256=sha256(args.plan),
                   model=args.model, torch=str(torch.__version__), cuda=torch.version.cuda,
                   transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                   preprocessing="query JSONL order, token limit 96, longest in batch 32, fused QKV + SDPA, CLS FP32 L2",
                   verified_files=checked, code={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                   runs={})
    mismatches = []
    query_file = "test.labeled.jsonl" if args.split == "test" else "dev.jsonl"
    for variant in plan["variants"]:
        args.eval = [(args.data/d/query_file, args.cache/d/"docs.npy")
                     for d in variant["domains"]]
        for item in variant["records"]:
            tag = item["tag"]
            start = time.perf_counter()
            torch.manual_seed(item["seed"])
            model = restore(item, args.model, args.root)
            metrics = fixed_eval(model, tokenizer, args, tag)
            match = None
            if args.split == "dev":
                match = {d: metrics[d+".dev"]["ranks_sha256"] == item["expected_dev"][d]["ranks_sha256"]
                         for d in variant["domains"]}
                mismatches.extend((tag, d) for d, ok in match.items() if not ok)
            row = {k:v for k,v in item.items() if k != "expected_dev"}
            row.update(id=variant["id"], role=variant["role"], comparison=variant["comparison"],
                       fixed=metrics, dev_rank_hash_match=match, seconds=time.perf_counter()-start,
                       **inventory(model))
            results["runs"][tag] = row
            dump(args.out/"summary.json", results)
            del model
    if mismatches:
        raise RuntimeError(f"Review changed dev rank hashes: {mismatches}")


if __name__ == "__main__":
    main()
