"""Summarize pre-defined 512-step paired contrasts without consuming held-out data."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
if __package__:
    from .a_compare import compare
else:
    from a_compare import compare


def document_contrast(left, right):
    """Conditional on a single seed. Resample whole aligned dev documents."""
    def endpoint(path):
        rows = map(json.loads,(path / "metrics.jsonl").read_text(encoding="utf-8-sig").splitlines())
        return [r["docs"] for r in rows if r["event"]=="dev"][-1]

    a,b = endpoint(left),endpoint(right)
    if [(d['id'], d['n_tokens']) for d in a] != [(d['id'], d['n_tokens']) for d in b]:
        raise ValueError('unaligned documents')
    delta = np.array([x['nll_sum']-y['nll_sum'] for x,y in zip(a,b)])
    lengths = np.array([x['n_tokens'] for x in a])
    indices = np.random.default_rng(14007).integers(len(a),size=(10000,len(a)))
    effects = delta[indices].sum(1)/lengths[indices].sum(1)
    return dict(wins=int((delta<0).sum()),ties=int((delta==0).sum()),
                ci95_pct=(100*np.expm1(np.quantile(effects,[.025,.975]))).tolist())


def summarize(root):
    names = ["hier_both", "a_no_skip", "a_native_scale", "a_neither",
             "a_half", "a_gain", "a_no_norm", "a_layer_norm", "a_repeat", "a_unique"]
    runs = {name: root / (name + "_223") for name in names}
    base = runs["hier_both"]
    data = {}
    for name in names[1:]:
        result = compare(runs[name], base)
        c = result["conditions"]
        if (c["steps"], c["batch"], c["seq"], c["lr"], c["seed"]) != (512,32,256,0.003,223):
            raise ValueError("not the prespecified pilot")
        if result["left"]["name"]!=name or result["right"]["name"]!="hier_both":
            raise ValueError("preset mismatch")
        data["hier_both"] = result["right"]
        data[name] = result["left"]
    for name, row in data.items():
        row.pop("path")
        if name != 'hier_both':
            row["vs_hier_documents"] = document_contrast(runs[name],base)
        row["vs_hier_pct"] = 100*math.expm1(row["nll"]-data["hier_both"]["nll"])
    def pct(a,b):
        return 100*math.expm1(data[a]["nll"]-data[b]["nll"])
    return dict(conditions=c, runs=list(data.values()),
                dev_tokens=result["dev_tokens"], dev_documents=result["dev_documents"],
                repeat_vs_unique_documents=document_contrast(runs['a_repeat'],runs['a_unique']),
                repeat_vs_unique_pct=pct("a_repeat","a_unique"),
                skip_dense_pct=pct("hier_both","a_no_skip"),
                skip_native_pct=pct("a_native_scale","a_neither"),
                dense_with_skip_pct=pct("hier_both","a_native_scale"),
                dense_without_skip_pct=pct("a_no_skip","a_neither"),
                interaction_nats=(data["hier_both"]["nll"]-data["a_no_skip"]["nll"]
                                  -data["a_native_scale"]["nll"]+data["a_neither"]["nll"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    torch.set_num_threads(1)
    print(json.dumps(summarize(p.parse_args().raw), indent=2, allow_nan=False))
