"""Calibrate on train text only. Access relevance labels during explicit evaluation."""
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from . import bench, calibrate, prune, encode
from .quant import quantize
from .compact import sensitivity, GRADIENT
from .artifact import export_model, load_compact, recipe, sha256 as file_sha


def fixed_eval(model, tok, args, variant):
    from mosaic8.search.evaluate import evaluate
    results = {}
    for qfile, index in args.eval:
        qfile = Path(qfile)
        docs = qfile.with_name("docs.jsonl")
        split = "test" if qfile.name == "test.labeled.jsonl" else qfile.stem
        name = qfile.parent.name + "." + split
        with qfile.open(encoding="utf8") as f:
            queries = [json.loads(line) for line in f if line.strip()]
        encoder = encode
        if args.graph:
            from .fast import fast_encode
            encoder = fast_encode
        workloads = [(name, queries, 96)]
        if args.stress:
            if qfile.stem != "dev":
                raise ValueError("Length stress is a dev-only diagnostic")
            from mosaic8.search.long import extend
            for placement in ("first", "last"):
                modified = list(extend(qfile.parent.name, queries, placement))
                for limit in (96, 256):
                    workloads.append((f"{name}.{placement}.{limit}", modified, limit))
        docs_hash, index_hash = file_sha(docs), file_sha(index)
        for key, items, length in workloads:
            texts_q = [q["text"] for q in items]
            embeddings = torch.cat([encoder(model, b).cpu() for b in tokenize(tok, texts_q, args.batch, length)])
            outfile = args.out / f"{variant}.{key}.ranks.jsonl"
            metrics = evaluate(docs, items, index, embeddings, out=outfile)
            print(variant, key, metrics["ndcg10"], metrics["recall50"], flush=True)
            qhash = (file_sha(qfile) if key == name else
                     hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest())
            results[key] = dict(ndcg10=metrics["ndcg10"], recall50=metrics["recall50"],
                                n=len(items), docs_sha256=docs_hash, queries_sha256=qhash,
                                index_sha256=index_hash, ranks_sha256=file_sha(outfile),
                                index_bytes=Path(index).stat().st_size, max_length=length)
    return results


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def texts(path, seed, context=None):
    with open(path, encoding="utf8") as f:
        queries = [json.loads(line) for line in f if line.strip()]
    if context:
        from mosaic8.search.long import extend
        queries = extend(Path(path).parent.name, queries, context)
    result = [q["text"] for q in queries]
    random.Random(seed).shuffle(result)
    return result


def tokenize(tok, data, size, length, fixed=False):
    for k in range(0, len(data), size):
        x = tok(data[k:k+size], max_length=length, padding="max_length" if fixed else True,
                truncation=True, return_tensors="pt")
        yield {key: tensor.cuda() for key, tensor in x.items()}


def load(path, dtype):
    from transformers import AutoModel
    return AutoModel.from_pretrained(path, local_files_only=True, weights_only=True,
                                     dtype=dtype, attn_implementation="sdpa").eval().cuda()


@torch.no_grad()
def main(argv=None):
    import transformers
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=r"D:\MosaicVIII\bge-m3")
    parser.add_argument("--texts", nargs="+", required=True, help="train JSONL files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["fp16", "bf16", "function", "magnitude"])
    parser.add_argument("--drop", type=float, default=.125)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fit", type=int, default=192)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--length", type=int, default=48)
    parser.add_argument("--repeat", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steady", type=float, default=0, help="minimum throughput window in seconds, B>1")
    parser.add_argument("--eval", nargs=2, action="append", default=[], metavar=("QUERIES", "INDEX"))
    parser.add_argument("--map", help="bake a trained map before each transformation")
    parser.add_argument("--graph", action="store_true", help="Fuse QKV, compute CLS tail only, capture CUDA graph")
    parser.add_argument("--rounds", type=int, default=1, help="alternating forward/reverse order")
    parser.add_argument("--keep-tail", type=int, default=0, help="preserve last N layers unchanged")
    parser.add_argument("--export", help="write full encoder(s) to this directory, outside result tree")
    parser.add_argument("--compact", help="apply a previously fitted small mask to variant compact")
    parser.add_argument("--kd-steps", type=int, default=96)
    parser.add_argument("--kd-lr", type=float, default=.002)
    parser.add_argument("--kd-rank", type=int, default=4)
    parser.add_argument("--distill-index", nargs="+", default=[], help="NPY document indices for KL")
    parser.add_argument("--recipes", nargs="+", default=[], help="variant=mask.pt pairs")
    parser.add_argument("--longest", action="store_true", help="time longest remaining train texts")
    parser.add_argument("--timing-context", choices=["first", "last"],
                        help="synthetic long-context timing only. Fit inputs stay unchanged")
    parser.add_argument("--length-fit", choices=["kd", "both"],
                        help="prefix 25 percent of train questions with independent synthetic text")
    parser.add_argument("--stress", action="store_true", help="dev-only context stress, placement x length")
    parser.add_argument("--ridge", help="apply one trained NPZ ridge head to all variants and time it")
    parser.add_argument("--overlay", action="store_true", help="use a shared mask across overlapping maps")
    parser.add_argument("--delta-base", help="shared .mask.pt file for .m8d differential recipes")
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=True, parents=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pools = [texts(path, args.seed) for path in args.texts]
    data = [x for pair in zip(*pools) for x in pair]
    if len(data) <= args.fit:
        raise ValueError("Need more train texts than --fit")
    fit = list(tokenize(tok, data[:args.fit], args.batch, 96))
    train_batches = fit
    if args.length_fit:
        from .contexts import augment
        mixed = augment(data[:args.fit])
        pivot = len(mixed) - len(mixed)//4
        train_batches = [*tokenize(tok, mixed[:pivot], args.batch, 96),
                         *tokenize(tok, mixed[pivot:], args.batch, 256)]
        if args.length_fit == "both":
            fit = train_batches
    pool = data[args.fit:]
    if args.timing_context:
        extended = [texts(path, args.seed, args.timing_context) for path in args.texts]
        pool = [x for pair in zip(*extended) for x in pair][args.fit:]
    if args.longest:
        ids = tok(pool, truncation=False)["input_ids"]
        pool = [pool[i] for i in sorted(range(len(ids)), key=lambda i: -len(ids[i]))]
    sample = pool[:max(4*args.batch, args.repeat)]
    single = list(tokenize(tok, sample, 1, args.length, True))
    large = list(tokenize(tok, (sample*args.batch)[:4*args.batch], args.batch, args.length, True))
    meta = dict(args={**vars(args), "out": str(args.out)}, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                fit_sha256=hashlib.sha256(json.dumps(data[:args.fit]).encode()).hexdigest())
    if args.length_fit:
        meta["mixed_sha256"] = hashlib.sha256(json.dumps(mixed).encode()).hexdigest()
        meta["long_train"] = len(mixed)-pivot
    dump(args.out/"config.json", meta)
    ref = None
    recipes = dict(pair.split("=", 1) for pair in args.recipes)
    if args.compact:
        recipes["compact"] = args.compact
    if {"fp16", "bf16"} & recipes.keys():
        raise ValueError("Cannot replace reference variants")
    sequence = [(r, v) for r in range(args.rounds)
                for v in (args.variants[::-1] if r % 2 else args.variants)]
    for r_id, variant in sequence:
        tag = variant if not r_id else f"{variant}.r{r_id}"
        started = time.perf_counter()
        dtype = torch.bfloat16 if variant in {"bf16", "int4bf", "w4bf"} else torch.float16
        model = load(args.model, dtype)
        info = {"variant": variant, "attention": model.config._attn_implementation,
                "dtype": str(dtype), "round": r_id, "graph": args.graph}
        original_bias = None
        if args.map:
            from mosaic8.train import apply_map
            if args.overlay and variant in recipes:
                original_bias = [layer.output.dense.bias.detach().clone() for layer in model.encoder.layer]
                info["overlay"] = True
            model = apply_map(model, args.map)
            if hasattr(model, "_m8_backup"):
                del model._m8_backup
            info["map_sha256"] = file_sha(args.map)
            info["map_bytes"] = Path(args.map).stat().st_size
        if variant in recipes:
            path = recipes[variant]
            model = load_compact(model, path, args.map, original_bias, args.delta_base)
            del original_bias
            info["recipe"] = dict(file=path, sha256=file_sha(path), bytes=Path(path).stat().st_size)
            if args.delta_base:
                info["shared_mask"] = dict(file=args.delta_base, sha256=file_sha(args.delta_base),
                                           bytes=Path(args.delta_base).stat().st_size)
        elif variant in {"int8", "int4", "int4bf", "w8", "w4", "w4bf"}:
            try:
                info["quant"] = quantize(model, 8 if "8" in variant else 4, native=variant.startswith("int"))
            except (RuntimeError, AttributeError, NotImplementedError) as exc:
                info["quant_error"] = str(exc)
                print(variant, str(exc)[:250], flush=True)
                dump(args.out/f"{tag}.error.json", info)
                del model
                continue
        elif variant not in {"fp16", "bf16"}:
            stats = calibrate(model, fit, args.width)
            mode, _, pct = variant.partition("-")
            mode, _, objective = mode.partition("+")
            if objective not in {"", "gain", "rank", "rankgain", "lora", "ranklora"}:
                raise ValueError(f"Unknown objective {objective}")
            kd = bool(objective) or mode.endswith("kd")
            gains = {} if "gain" in objective else None
            factors = {} if "lora" in objective else None
            if kd:
                from .distill import capture_targets, fit_bias
                mode = mode.removesuffix("kd")
                teacher = capture_targets(model, train_batches)
            if mode in GRADIENT:
                sensitivity(model, fit, stats, args.width, args.seed)
            layers = range(len(model.encoder.layer)-args.keep_tail)
            manifest = prune(model, stats, float(pct)/100 if pct else args.drop,
                             mode, args.width, args.seed, layers)
            if kd:
                docs = None
                if "rank" in objective:
                    import numpy as np
                    if not args.distill_index:
                        raise ValueError("Ranking KD requires --distill-index")
                    docs = torch.cat([torch.from_numpy(np.load(path)).float()
                                      for path in args.distill_index]).cuda()
                    info["distill_indices"] = {path: file_sha(path) for path in args.distill_index}
                info["kd"] = fit_bias(model, train_batches, teacher, manifest, args.kd_steps,
                                      args.kd_lr, args.seed, gains=gains, docs=docs,
                                      factors=factors, rank=args.kd_rank)
                del teacher, docs
            dump(args.out/f"{tag}.mask.json", manifest)
            if not r_id:
                info["recipe"] = recipe(model, manifest, args.out/f"{tag}.mask.pt",
                                        info.get("map_sha256"), gains, factors)
            del stats
        if args.export and not r_id:
            if args.ridge:
                raise ValueError("Keep ridge NPZ separate from the exported model")
            info["export"] = export_model(model, Path(args.export)/f"{tag}.pt", large[0])
        if args.ridge:
            from .compact import Ridge
            model.retrieval_head = Ridge(args.ridge).eval().cuda()
            info["ridge"] = dict(path=args.ridge, sha256=file_sha(args.ridge), bytes=Path(args.ridge).stat().st_size)
        encoder = encode
        if args.graph:
            from .fast import fast_encode, fuse_qkv, Replay
            original = torch.cat([encode(model, b).cpu() for b in large])
            fuse_qkv(model)
            encoder = fast_encode
            fused = torch.cat([encoder(model, b).cpu() for b in large])
            info["fused_min_cos_hf"] = (fused*original).sum(-1).min().item()
            info["fused_max_abs_hf"] = (fused-original).abs().max().item()
            if not info["fused_min_cos_hf"] > .995:
                raise RuntimeError(f"Fused encoder diverged from HF: {info}")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        info["prepare_s"] = time.perf_counter()-started
        for shape, batches in [("single", single), ("large", large)]:
            measured = encoder
            if args.graph:
                with torch.inference_mode():
                    measured = Replay(model, batches[0])
                    test = batches[-1]
                    check = (measured(model, test) - encoder(model, test)).abs().max().item()
                    info[shape+"_replay_max_abs"] = check
                    if not check < .001:
                        raise RuntimeError(f"CUDA replay diverged: {check}")
            info[shape] = bench(model, batches, args.warmup, args.repeat, encode_fn=measured,
                                steady=args.steady if shape == "large" else 0)
            del measured
            r = info[shape]
            print(variant, shape, r["p50_ms"], r["p95_ms"], r["queries_per_s"], flush=True)
        y = torch.cat([encoder(model, x).cpu() for x in large])
        if ref is None:
            ref = y
        info["mean_cos_first"] = (ref*y).sum(-1).mean().item()
        dump(args.out/f"{tag}.json", info)
        if args.eval and not r_id:
            info["fixed"] = fixed_eval(model, tok, args, variant)
            dump(args.out/f"{tag}.json", info)
        del model


if __name__ == "__main__":
    main()
