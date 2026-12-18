"""Audit dev results and export one row per training directory (stdlib only)."""
import argparse
import csv
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(dev):
    nll, n = dev["nll_sum"], dev["tokens"]
    if not math.isfinite(nll) or nll < 0 or n <= 0:
        raise ValueError("invalid dev totals")
    if "docs" in dev:
        docs = dev["docs"]
        if len({d["doc_id"] for d in docs}) != len(docs):
            raise ValueError("repeated document")
        if sum(d["tokens"] for d in docs) != n or not math.isclose(
                math.fsum(d["nll_sum"] for d in docs), nll, rel_tol=1e-9):
            raise ValueError("document totals disagree")
    ppl = math.exp(nll / n)
    if not math.isclose(ppl, dev["ppl"], rel_tol=1e-8):
        raise ValueError("PPL mismatch")
    return ppl


def record(folder):
    a = read(folder / "args.json")
    m = read(folder / "meta.json") if (folder / "meta.json").exists() else {}
    metrics = folder / "metrics.jsonl"
    last = {}
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            current = json.loads(line)
            if current["step"] <= last.get("step", 0):
                raise ValueError("metrics order")
            last = current
    final = (folder / "result.json").exists()
    r = read(folder / "result.json") if final else last
    for key in ("variant", "seed"):
        if m.get(key, a[key]) != a[key] or r.get(key, a[key]) != a[key]:
            raise ValueError(key)
    steps, seconds = r.get("step", 0), r.get("seconds", 0)
    tokens = steps * a["context"] * a["batch"]
    target = a.get("stop_at") or a["steps"]
    timed = a.get("seconds", 0)
    status = "partial"
    if final:
        if tokens != r["tokens"] or seconds <= 0 or not steps:
            raise ValueError("training counters")
        if m and (m["files"] != r["files"] or m["params"] != r["params"]):
            raise ValueError("metadata mismatch")
        met = seconds >= timed if timed else steps == target
        status = "complete" if met else "short"
    dev = r.get("dev") if final else None
    return dict(run=folder.name, status=status, variant=a["variant"], seed=a["seed"],
                lr=a["lr"], ffn_lr=a.get("ffn_lr"), local_lr=a.get("local_lr"),
                params=m.get("params", r.get("params")), target_steps=target,
                graph=a.get("graph",False), probe_a=a.get("probe_a",False),
                graph_prepare_s=r.get("graph_prepare_s"),
                deterministic=a.get("deterministic",False), prepare_s=r.get("prepare_s"),
                target_seconds=timed, steps=steps, tokens=tokens, seconds=seconds,
                wall_seconds=r.get("wall_seconds"), tok_s=tokens/seconds if seconds and not a.get("probe_a") else None,
                peak_bytes=last.get("peak_bytes"), dev_tokens=dev["tokens"] if dev else None,
                dev_nll_sum=dev["nll_sum"] if dev else None,
                dev_ppl=score(dev) if dev else None, sha256=r.get("sha256"))


def collect(root):
    rows = []
    for file in sorted(root.glob("*/args.json")):
        try:
            rows.append(record(file.parent))
        except Exception as exc:
            raise ValueError(file.parent.name) from exc
    if not rows:
        raise ValueError(f"No training runs in {root}")
    return rows


def export(rows, out):
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    export(collect(args.runs), args.csv)
