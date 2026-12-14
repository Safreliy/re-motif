"""Verify paired examples, predictions, hashes and accuracies from GPU NPZ logs."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np

from audit_splits import manifest, require
from stats import describe


def check(path, tasks, split, test=None):
    job = json.loads(path.with_suffix(".json").read_bytes())
    require(job["id"] == path.stem and job["split"] == split, path)
    task = job["task"]
    t = tasks[task]
    require(t["split"] == ("target" if split == "test" else "validation"), task)
    key = (task, job["bank"], job["support"])
    k = job["k"]
    if k:
        train = [x[:k] for x in t["support"][str(key[-1])]]
        require(k > 0 and all(len(x) == k for x in train), path)
    else:
        require(t["split"] == "target" and key[-1] == 0, path)
        train = t["fit"]
        if job.get("epochs"):
            steps = 400 if job["method"] in ("cnn","cnn_aug") else 512 if task=="c10all" else 160
            require(job["n_unique"] == sum(map(len,train)) and job["steps"] == steps,
                    "full schedule")
        else:
            require(job["method"] in ("iv_static","iv_grow","linear_q4"),"full coverage")
    cases = test[task] if split == "test" else t["hold" if split == "validation" else "confirm"]
    require(list(map(len, train)) == job["counts"], path)
    require(sha256(path.read_bytes()).hexdigest() == job["npz_sha"], path)
    pt = path.with_suffix(".pt")
    if pt.exists():
        require(sha256(pt.read_bytes()).hexdigest() == job["pt_sha"], pt)
    y = np.repeat(np.arange(len(cases)), list(map(len, cases)))
    with np.load(path, allow_pickle=False) as raw:
        for name, expected in (("example_id", np.concatenate(cases)),
                               ("support_id", np.concatenate(train)), ("y", y)):
            require(np.array_equal(raw[name], expected), f"{path} {name}")
        pred = raw["pred"]
        require(pred.dtype.kind in "iu", path)
        outputs = {}
        for field, tag in (("logits", "hard"), ("soft_logits", "soft")):
            if tag == "soft" and "soft_acc" not in job and field not in raw:
                continue
            logits = raw[field]
            require(logits.shape == (len(y), len(cases)) and np.isfinite(logits).all(), path)
            ids = logits.argmax(axis=1)
            hit = ids == y
            require(abs(hit.mean()-job["acc" if tag == "hard" else "soft_acc"]) < 1e-6, path)
            if tag == "hard":
                require(np.array_equal(pred, ids) and hit.sum() == job["correct"]
                        and len(y) == job["n"], path)
            outputs[tag] = hit
    return job, key, y, pred, outputs, pt.exists()


def audit(folder, split="validation", test=None):
    tasks = manifest()["tasks"]
    groups = defaultdict(lambda: defaultdict(dict))
    n = checked = predictions = 0
    for file in sorted(folder.glob("*.npz")):
        job, key, y, pred, outputs, saved = check(file, tasks, split, test)
        n += 1
        checked += int(saved)
        predictions += len(y)
        ds = tasks[key[0]]["dataset"]
        m = job["method"]
        group = groups[f"{ds}_K{job['k']}"][m]
        require(key not in group, file)
        group[key] = (pred, y, outputs)
    require(n > 0, folder)
    result = dict(plan=folder.name, split=split, jobs=n, predictions=predictions,
                  pt_verified=checked, groups={})
    for label, methods in groups.items():
        summary = {}
        for m, cells in methods.items():
            tags = sorted(cells[next(iter(cells))][2])
            info = {tag: describe({key: 100*hit[tag].mean() for key, (_, _, hit) in cells.items()})
                    for tag in tags}
            per_class = {}
            for t in info["hard"]["axes"][0]:
                hits = [out["hard"].reshape(-1, 150 if split == "validation"
                        else (1000 if t == "c10all" else 100)) for (name, _, _), (_, _, out)
                        in cells.items() if name == t]
                per_class[t] = (100*np.mean(hits, axis=(0, 2))).tolist()
            info["class_pct"] = per_class
            summary[m] = info
        pairs = {}
        for a, b in (("static", "local"), ("cnn_aug", "cnn"), ("static", "fixed"),
                     ("static", "soft"), ("grow", "static"), ("growth", "static")):
            if a not in methods or b not in methods:
                continue
            common = sorted(methods[a].keys() & methods[b].keys())
            if not common:
                continue
            paired = {}
            for key in common:
                pa, _, ha = methods[a][key]
                pb, _, hb = methods[b][key]
                i, j = ha["hard"], hb["hard"]
                paired[key] = [int((pa != pb).sum()), int((i & ~j).sum()), int((~i & j).sum()), len(i)]
            delta = describe({key: 100*(v[1]-v[2])/v[3] for key, v in paired.items()})
            delta["counts"] = {t: np.sum([v for k, v in paired.items() if k[0] == t], axis=0).tolist()
                               for t in delta["axes"][0]}
            pairs[a+"-"+b] = delta
        result["groups"][label] = dict(methods=summary, pairs=pairs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--split", choices=("validation", "confirm", "test"), default="validation")
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    require((args.split == "test") == bool(args.test), "test indices only for test")
    test = json.loads(args.test.read_bytes()) if args.test else None
    print(json.dumps([audit(folder, args.split, test) for folder in args.folders],
                     ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
