"""Report numerical differences by domain, without combining support replicates as new images."""
from collections import Counter
import json
from pathlib import Path
import sys


def summarize(rows):
    assert len(rows) == len({r["id"] for r in rows}) == 540
    out = {}
    for dataset, n in (("c100", 480), ("c10", 60)):
        block = [r for r in rows if r["dataset"] == dataset]
        assert len(block) == n and all(len(r["ids"]) == 2 for r in block)
        methods = Counter(r["method"] for r in block)
        assert len(methods) == 4 and all(v == n // 4 for v in methods.values())
        maxima = {name:max(r[name] for r in block)
                  for name in ("logits", "gradients", "tied", "fp32_max", "cpu64_vs_rtx32")}
        mismatch = {}
        for left, right in (("cpu64", "oracle64"), ("cpu32", "rtx32"), ("cpu64", "rtx32")):
            errors = []
            for r in block:
                a, b = r["classes"][left], r["classes"][right]
                assert len(a) == len(b) == 2
                for idx, u, v in zip(r["ids"], a, b):
                    if u != v:
                        errors.append(dict(map=r["id"], image=idx, left=u, right=v))
            mismatch[left + "_vs_" + right] = errors
        out[dataset] = dict(maps=n, inputs=n*2, methods=methods,
            unique_ids=len({idx for r in block for idx in r["ids"]}),
            min_active_both=min(len(r["active_both"]) for r in block),
            max_error=maxima, class_differences=mismatch)
    return out


if __name__ == "__main__":
    rows = [json.loads(r) for r in Path(sys.argv[1]).read_bytes().splitlines()]
    print(json.dumps(summarize(rows), allow_nan=False, indent=2))
