"""Build a D selection from saved development results only. Runs without torch."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).parent / "results"
DOMAINS = ("pg", "fiqa")
SEEDS = (17, 18, 19)
SCREEN = {
    "d8a": ("variance-18.75", "adaptive-25", "adaptive-31.25", "adaptive-37.5"),
    "d8b": ("variancekd-25", "variancekd-37.5", "adaptivekd-37.5", "adaptivekd-43.75",
             "adaptivekd-50"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def development_screen(root):
    rows = []
    for series, names in SCREEN.items():
        for name in names:
            deltas = {domain: [] for domain in DOMAINS}
            speed = []
            for seed in SEEDS:
                folder = root/series/f"s{seed}.L48"
                cand, ref = [read(folder/f"{k}.json") for k in [name, "fp16"]]
                if (cand["large"]["batch"] != 32 or cand["large"]["length"] != 48
                        or cand["large"]["tokens_sha256"] != ref["large"]["tokens_sha256"]):
                    raise ValueError(f"Unpaired timing in {folder}")
                speed.append(cand["large"]["queries_per_s"])
                for domain in DOMAINS:
                    x, y = [d["fixed"][domain+".dev"] for d in (cand, ref)]
                    if any(x[k] != y[k] for k in ("queries_sha256", "docs_sha256", "index_sha256")):
                        raise ValueError(f"Unpaired development inputs in {folder}")
                    deltas[domain].append(x["ndcg10"]-y["ndcg10"])
            mean = {k: statistics.mean(v) for k,v in deltas.items()}
            rows.append(dict(series=series, name=name, median_qps=statistics.median(speed),
                             delta_ndcg10=mean, eligible=min(mean.values()) >= -.01))
    return sorted(rows, key=lambda r: -r["median_qps"])


def variant(root, folder, name, label, role, comparison="fp16", seeds=SEEDS):
    records, paths = [], []
    for seed in seeds:
        where = root/folder.format(seed=seed)
        obj = read(where/f"{name}.json")
        cfg = read(where/"config.json")["args"]
        record = dict(seed=seed, tag=label if len(seeds)==1 else f"{label}.s{seed}",
                      source=str(where.relative_to(root).as_posix())+f"/{name}.json",
                      overlay=obj.get("overlay", False), dtype=obj["dtype"],
                      expected_dev={d:obj["fixed"][d+".dev"] for d in DOMAINS})
        if not cfg["graph"] or cfg["batch"] != 32:
            raise ValueError("Replay expects the common fused SDPA path")
        if "recipe" in obj:
            mask = obj["recipe"]["file"].replace("\\", "/")
            if hashlib.sha256((root/mask).read_bytes()).hexdigest() != obj["recipe"]["sha256"]:
                raise ValueError(f"Incorrect mask {mask}")
            record.update(mask=mask, mask_sha256=obj["recipe"]["sha256"])
            paths.append(mask)
        if cfg.get("map"):
            path = cfg["map"].replace("\\", "/")
            record.update(map=path, map_sha256=obj["map_sha256"], map_seed=int(path.split(".")[-2]))
            if record["map_seed"] != seed + 64:
                raise ValueError("Expected matched map seeds 81–83 and D seeds 17–19")
            paths.append(path)
        if "quant" in obj:
            if obj["quant"]["execution"] != "_weight_int4pack_mm":
                raise ValueError("Only native INT4 uses the paired graph here")
            record["int4"] = True
        records.append(record)
    return dict(id=label, domains=list(DOMAINS), comparison=comparison, role=role,
                inputs=sorted(set(paths)), seeds=list(seeds), records=records)


def build(root=ROOT):
    screen = development_screen(root)
    best = next(r for r in screen if r["eligible"])
    rows = [variant(root, "d8a/s17.L48", "fp16", "fp16", "control", "paired FP16 baseline", (17,)),
            variant(root, "d3", "bf16", "bf16", "control", "fp16", (17,)),
            variant(root, "d3", "int4bf", "int4bf", "exploratory", "bf16", (17,))]
    for series, name in dict.fromkeys([(best["series"], best["name"]), ("d8a", "variance-18.75"),
                                        ("d8b", "adaptivekd-37.5"), ("d8b", "variancekd-25")]):
        role = "primary" if name == best["name"] else "exploratory"
        rows.append(variant(root, series+"/s{seed}.L48", name, name, role))
    for folder, tag in (("d14pg", "pg5r"), ("d14full", "fiqa12"),
                        ("d14random", "fiqa11r_random"), ("d14fiqa", "fiqa11r")):
        where = folder + "/s{seed}.L48"
        rows.append(variant(root, where, "fp16", tag, "exploratory"))
        combined = variant(root, where, "bias", tag+"_D", "exploratory", "fp16")
        combined["additional_comparisons"] = [tag, best["name"]]
        if [r["mask_sha256"] for r in combined["records"]] != [
                r["mask_sha256"] for r in rows[3]["records"]]:
            raise ValueError("Combination must use primary D masks")
        rows.append(combined)
        if folder == "d14full":
            rows.append(variant(root, where, "var", tag+"_shared18", "exploratory", tag))
            rows.append(variant(root, where, "variance-18.75", tag+"_refit18", "exploratory", tag+"_shared18"))
    return dict(series="D",
                threshold_reference="fp16", threshold_mean_delta_ndcg10=-0.01,
                quality="Fixed BGE index, JSONL order, batch 32 padded to longest, limit 96, fused QKV SDPA, CLS FP32 L2",
                pairing="mask seed 17/18/19 with map 81/82/83, deterministic fp16 broadcast across pairs", revision="5617a9f61b028005a4858fdac845db406aefb181",
                rule="Median B32 L48 q/s among shared masks with both mean dev nDCG@10 deltas >= -0.01",
                screen=screen, primary=best["name"], variants=rows,
                commands={s:f"python -m mosaic8.inference.replay --plan d_selection.json --split {s} --out d_{s}"
                          for s in ("dev", "test")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(build(), indent=2, allow_nan=False)+"\n", encoding="utf8")
