"""Paired dev-only analysis for the six new runs selected by extract_motifs."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, stdev

SEEDS = (61, 73, 89)
PRIMARY = list(range(8, 60))
FULL = list(range(60))


def validate(rows, selection):
    first, end = rows[0], rows[-1]
    if first["event"] != "start" or end["event"] != "end":
        raise ValueError("Incomplete log")
    if first["data_sha256"] != selection["data_sha256"]:
        raise ValueError("Unexpected dataset")
    plan = selection["proposal"]
    cfg = first["config"]
    model = cfg["model"]
    kind, seed = model["kind"], cfg["seed"]
    if kind not in ("hier", "flat") or seed not in SEEDS:
        raise ValueError("Unexpected kind or seed")
    if (model.get("stage_skip") or model.get("stage_scale", "native") != "native"
            or cfg["steps"] != 4096 or cfg["batch"] != 32 or cfg["lr"] != .003
            or end["step"] != 4096 or end["tokens"] != 4096*8192):
        raise ValueError("Unexpected training protocol")
    expected = plan["flat_control"] if kind == "flat" else plan["model_patch"]["motif_routes"]
    if first["routes"] != expected or end["routes"] != expected:
        raise ValueError("Unexpected route matrix")
    if kind == "hier" and model.get("motif_routes") != expected:
        raise ValueError("Expected selected motif in model config")
    dev = [r for r in rows if r["event"] == "dev" and r["step"] == 4096]
    if len(dev) != 1 or [d["id"] for d in dev[0]["docs"]] != FULL:
        raise ValueError("Expected one complete final dev measurement")
    docs = dev[0]["docs"]
    if any(d["n_tokens"] <= 0 or not math.isfinite(d["nll_sum"]) for d in docs):
        raise ValueError("Invalid document statistics")
    if (sum(d["n_tokens"] for d in docs) != dev[0]["n_tokens"] or not math.isclose(
            math.fsum(d["nll_sum"] for d in docs), dev[0]["nll_sum"], rel_tol=1e-10)):
        raise ValueError("Corrupted totals")
    common = dict(cfg, model={k:v for k,v in model.items() if k not in ("kind","motif_routes")})
    return (seed,kind), dict(docs=docs, common=common, budget=first["budget"], train_s=end["train_s"])


def aggregate(docs, ids):
    n = sum(docs[i]["n_tokens"] for i in ids)
    total = math.fsum(docs[i]["nll_sum"] for i in ids)
    return dict(n_tokens=n, nll_sum=total, nll=total/n, ppl=math.exp(total/n))


def compare(runs, ids):
    pairs, deltas = [], []
    for seed in SEEDS:
        controls = runs[seed,"flat"]
        new = runs[seed,"hier"]
        if controls["common"] != new["common"] or controls["budget"] != new["budget"]:
            raise ValueError("Unmatched pair")
        a = aggregate(new["docs"],ids)
        b = aggregate(controls["docs"],ids)
        delta = a["nll"]-b["nll"]
        deltas.append(delta)
        pairs.append(dict(seed=seed, auto=a, flat=b, ratio=math.exp(delta),
                          train_s_auto=new["train_s"], train_s_flat=controls["train_s"]))
    # Same resampled documents across all seeds. Seed variation reported separately.
    tokens = [d["n_tokens"] for d in runs[SEEDS[0],"flat"]["docs"]]
    for r in runs.values():
        if [d["n_tokens"] for d in r["docs"]] != tokens:
            raise ValueError("Mismatched document lengths")
    changes = {i:mean(runs[s,"hier"]["docs"][i]["nll_sum"] -
                      runs[s,"flat"]["docs"][i]["nll_sum"] for s in SEEDS) for i in ids}
    rng = Random(13089)
    samples = []
    for _ in range(2000):
        chosen = rng.choices(ids,k=len(ids))
        samples.append(math.exp(math.fsum(changes[i] for i in chosen) /
                                sum(tokens[i] for i in chosen)))
    samples.sort()
    return dict(ids=ids, pairs=pairs, geometric_ratio=math.exp(mean(deltas)),
                log_ratio_sd=stdev(deltas), doc_bootstrap_95=[samples[49],samples[1949]])


def evaluate(selection, paths):
    plan = selection["proposal"]
    if plan["selection_ids"] != list(range(8)) or plan["evaluation_ids"] != PRIMARY:
        raise ValueError("Unexpected selection split")
    runs, hashes = {}, {}
    for path in paths:
        raw = (path/"metrics.jsonl").read_bytes()
        key, data = validate([json.loads(line) for line in raw.splitlines()],selection)
        if key in runs:
            raise ValueError("Duplicate run")
        runs[key] = data
        hashes[path.name] = sha256(raw).hexdigest()
    if len(runs) != 6:
        raise ValueError("All three pairs required")
    return dict(primary=compare(runs,PRIMARY), full=compare(runs,FULL),
                hashes=hashes, selection=plan, data_sha256=selection["data_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection",type=Path)
    parser.add_argument("runs",type=Path,nargs=6)
    args = parser.parse_args()
    print(json.dumps(evaluate(json.loads(args.selection.read_text()),args.runs),
                     indent=2,allow_nan=False))
