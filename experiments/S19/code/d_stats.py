"""Paired Qwen3 contrasts from document receipts with chapter and seed intervals."""
from collections import defaultdict
import gzip
import json
import math
from statistics import mean, stdev


def read_cells(path):
    records = defaultdict(dict)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["key"], row["domain"]
            doc = row["document_sha256"]
            if doc in records[key] or row["targets"] <= 0 or not math.isfinite(row["nll"]):
                raise ValueError("Invalid or duplicate D document row")
            records[key][doc] = row
    return records


def check_totals(cells, points):
    if set(cells) != set(points):
        raise ValueError("D document cells do not match the summary")
    for key, docs in cells.items():
        count = sum(row["targets"] for row in docs.values())
        nll = math.fsum(row["nll"] for row in docs.values())
        point = points[key]
        if count != point["targets"] or not math.isclose(nll, point["nll"], abs_tol=1e-9):
            raise ValueError("D document totals do not match the summary")
        if not math.isclose(point["nll_per_token"], nll / count) or not math.isclose(point["perplexity"], math.exp(nll / count)):
            raise ValueError("D derived NLL/PPL do not match the summary")


def paired(cells, domain, pairs, reps):
    import numpy as np

    rng = np.random.default_rng(19_027)
    reference = cells[pairs[0][0], domain]
    docs = sorted(reference)
    labels = sorted({row["group_sha256"] for row in reference.values()})
    membership = np.asarray([labels.index(reference[doc]["group_sha256"]) for doc in docs])
    weights = np.asarray([reference[doc]["targets"] for doc in docs])
    delta = []
    for left, right in pairs:
        a, b = cells[left, domain], cells[right, domain]
        if set(a) != set(b) or set(a) != set(reference):
            raise ValueError("Paired D comparisons use different documents")
        for current in (a, b):
            if any((current[doc]["targets"], current[doc]["group_sha256"]) !=
                   (reference[doc]["targets"], reference[doc]["group_sha256"]) for doc in docs):
                raise ValueError("D paired denominator or chapter mismatch")
        delta.append([a[doc]["nll"] - b[doc]["nll"] for doc in docs])
    delta = np.asarray(delta)
    by_seed = [float(v) for v in delta.sum(1) / weights.sum()]
    center = mean(by_seed)
    seed_ci = None
    if len(by_seed) == 3:
        radius = 4.302652729696142 * stdev(by_seed) / math.sqrt(3)
        seed_ci = [center - radius, center + radius]

    # Preserve pairing by applying one draw of documents or chapters to both arms and all sampled seeds.
    sampled_docs = rng.integers(len(docs), size=(reps, len(docs)))
    doc_delta = delta.mean(0)[sampled_docs].sum(1) / weights[sampled_docs].sum(1)
    members = np.eye(len(labels), dtype=np.int32)[membership]
    chapter_delta = delta @ members
    chapter_targets = weights @ members
    sampled_chapters = rng.integers(len(labels), size=(reps, len(labels)))
    chapter_denominator = chapter_targets[sampled_chapters].sum(1)
    group_delta = chapter_delta.mean(0)[sampled_chapters].sum(1) / chapter_denominator
    sampled_seeds = rng.integers(len(pairs), size=(reps, len(pairs)))
    joint = chapter_delta[sampled_seeds[:, :, None], sampled_chapters[:, None, :]].sum(2).mean(1) / chapter_denominator

    def ci(sample):
        return np.percentile(sample, [2.5, 97.5]).tolist()

    return {"delta_nll_per_token": center, "geometric_ppl_ratio": math.exp(center),
            "by_seed": by_seed, "seed_t95": seed_ci, "doc_bootstrap95": ci(doc_delta),
            "chapter_or_doc_bootstrap95": ci(group_delta),
            "seed_and_chapter_or_doc_bootstrap95": ci(joint),
            "documents": len(docs), "groups": len(labels), "targets": int(weights.sum()),
            "left_right_keys": pairs}


def summarize(cells, chosen, cfg):
    reps = cfg["bootstrap_reps"]
    output = {}
    for domain in cfg["score_domains"]:
        table = {"vq_minus_bf16": paired(cells, domain, [("vq", "bf16")], reps)}
        for series in ("positions", "clock", "best_dev_intermediate"):
            contrasts = {
                "address_minus_vq": ("address", "vq"),
                "vq_lora_minus_vq": ("vq_lora", "vq"),
                "address_minus_vq_lora": ("address", "vq_lora"),
                "native_lora_minus_bf16": ("native_lora", "bf16"),
            }
            picked = [chosen[str(seed)][series] for seed in cfg["seeds"]]
            table[series] = {
                name: paired(cells, domain, [(row.get(a, a), row.get(b, b)) for row in picked], reps)
                for name, (a, b) in contrasts.items()
            }
        output[domain] = table
    return output


def dev_summary(dev, path, cfg):
    cells = read_cells(path)
    points = {(key, domain): point for key, scores in dev["baseline"].items()
              for domain, point in scores.items()}
    points.update({(row["key"], domain): point for row in dev["checkpoints"]
                   for domain, point in row["scores"].items()})
    check_totals(cells, points)
    return summarize(cells, dev["selected"], cfg)
