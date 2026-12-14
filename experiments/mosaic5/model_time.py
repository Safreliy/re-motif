"""Recompute K100 timing crossovers from raw run records, without a report engine."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def load(path):
    item = json.loads(path.read_bytes())
    assert item["id"] == path.stem
    assert 0 < item["fit_s"] <= item["seconds"]
    assert abs(item["end"] - item["start"] - item["seconds"]) < .001
    return item


def compare(source, target, cnn, key):
    """Use one bank per repeated deployment. Equivalent to pooling equal-sized strata."""
    bank_s = mean(row[key] for row in source.values())
    adapt_s = mean(row[key] for row in target)
    cnn_s = mean(row[key] for row in cnn)
    assert cnn_s > adapt_s
    real = bank_s / (cnn_s - adapt_s)
    first = math.floor(real) + 1
    assert bank_s / first + adapt_s < cnn_s <= bank_s / (first - 1) + adapt_s
    comparisons = {}
    for n in (33, 34):
        per_task = bank_s / n + adapt_s
        # Match once again by charging a fraction of each job's own source.
        paired = mean(source[t["bank"]][key] / n + t[key] - c[key] for t,c in zip(target, cnn, strict=True))
        assert abs(paired - (per_task - cnn_s)) < 1e-12
        comparisons[str(n)] = dict(v_s=per_task, v_minus_cnn_ms=paired * 1000)
    return dict(bank_s=bank_s, adapt_s=adapt_s, cnn_s=cnn_s, crossover=real,
                first_strictly_faster=first, per_task=comparisons)


def audit(root):
    lock = json.loads((root / "b50.lock.json").read_bytes())
    result = []
    for method in ("static", "frequency"):
        source = {}
        for i in range(5):
            path = root / "b50" / f"s_{method}_{i}.json"
            s = load(path)
            assert s["method"] == "source" and s["spatial"] and s["growth"] == (method == "frequency")
            assert s["bank"] == i and s["first_step"] == 0 and s["steps"] == 3000
            assert s["pt_sha"] == lock[f"b50/{path.stem}.pt"]
            source[i] = s
        for domain, tasks in (("c100", [f"c{i}" for i in range(12,20)]), ("c10", ["c10all"])):
            target, cnn = [], []
            for i in source:
                for task in tasks:
                    for r in range(3):
                        suffix = f"_{task}_100_{i}_{r}.json"
                        v = load(root / f"t100m{i}" / (method + suffix))
                        c = load(root / f"t100b{i}" / ("cnn_aug" + suffix))
                        for row in (v, c):
                            assert (row["task"],row["bank"],row["support"],row["k"],row["split"]) == (task,i,r,100,"test")
                            assert row["fit_s"] + row["inference_s"] <= row["seconds"]
                        assert v["source"] == "b50/" + source[i]["id"] + ".pt"
                        assert (v["method"],c["method"],v["steps"],c["steps"]) == (method,"cnn_aug",160,400)
                        target.append(v)
                        cnn.append(c)
            result.append(dict(method=method, domain=domain, sources=len(source), jobs_per_method=len(target),
                               fit=compare(source,target,cnn,"fit_s"), job=compare(source,target,cnn,"seconds")))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    print(json.dumps(audit(p.parse_args().runs), indent=2))
