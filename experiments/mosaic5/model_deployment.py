"""Cross-check compact matrix and control archives against locked source and history.

No CIFAR images are needed. Invoke with the runs directory, then one or more
frozen t*{m,v}*.zip files. A control plan also needs its paired matrix JSON.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

import codec
import data
from model_controls import randomize
from model_finish_audit import audit


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def check(root, archives):
    hard = {}
    plans = [path.stem for path in archives]
    assert len(plans) == len(set(plans))

    def selected(job, source, spec):
        key = job["id"]
        assert key not in hard
        hard[key] = spec

    observed = audit(root, plans, "test", selected)
    result = {}
    sources = {}
    lock = json.loads((root / "b50.lock.json").read_bytes())
    for path in archives:
        name = path.stem
        plan = json.loads((root / (name + ".plan")).read_bytes())
        assert plan["freeze_commit"] == "f8ab9eb6868ced44ab912c39b75be9d739873bae"
        assert plan["test_sha256"] == "20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086"
        counts = defaultdict(int)
        jobs = {r["id"]:r for r in plan["jobs"]}
        assert len(jobs) == len(plan["jobs"])
        with zipfile.ZipFile(path) as z:
            for row in json.loads(z.read("index.json")):
                meta = row["meta"]
                key = meta["id"]
                job = jobs.pop(key)
                assert row["raw"] == key + ".json"
                assert json.loads((root / name / row["raw"]).read_bytes()) == meta
                assert all(meta[k] == v for k, v in job.items()) and meta["split"] == "test"
                method, src = meta["method"], meta["source"]
                assert plan["expected_sha"][src] == lock[src]
                if src not in sources:
                    assert sha((root / src).read_bytes()) == lock[src]
                    sources[src] = codec.from_checkpoint(root / src)
                bank, task = [z.read(row[k] + "." + k) for k in ("bank", "task")]
                assert sha(bank) == row["bank"] and sha(task) == row["task"]
                m = codec.decode(bank, task)
                assert codec.budget(bank, task) == row["budget"]
                spec = m.hard_map()
                if job.get("finish"):
                    assert spec == hard.pop(key)
                seed = data.adapt_seed(meta["task"], meta["bank"], meta["support"])
                classes = 10 if meta["task"] == "c10all" else 5
                torch.manual_seed(seed)
                initial = sources[src].transfer(classes)
                assert sha(codec.floats(initial.head)) == meta["head_sha"]
                assert m.head.out_features == classes and m.defs == initial.defs
                if method == "fixed":
                    assert spec == initial.hard_map()
                if method == "discrete":
                    assert meta["immutable"] and codec.floats(initial.head) == codec.floats(m.head)
                else:
                    assert sha(json.dumps(spec, sort_keys=True).encode()) == meta["map_sha"]
                if name[-2] == "v":
                    matrix = name[:-2] + "m" + name[-1]
                    sibling = root / matrix / ("frequency_" + key.removeprefix(method + "_") + ".json")
                    frequency = json.loads(sibling.read_bytes())
                    for k in ("source", "head_sha", "task", "bank", "support", "k"):
                        assert meta[k] == frequency[k]
                    with np.load(sibling.with_suffix(".npz")) as a, np.load(root / name / (key + ".npz")) as b:
                        for field in ("example_id", "support_id"):
                            np.testing.assert_array_equal(a[field], b[field])
                    if method != "discrete":
                        for k in ("sampled_sha", "aug_sha"):
                            assert meta[k] == frequency[k]
                if method == "free":
                    assert meta["map_sha"] == frequency["map_sha"]
                    assert hasattr(m.bank, "leaf") and not hasattr(m.bank, "taps")
                    assert all(v == 8 * (len(task) + len(bank)) for v in row["budget"]["total"].values())
                else:
                    private = method == "randomize"
                    if private:
                        randomize(initial, seed=seed)
                        assert torch.equal(initial.bank.taps, m.bank.taps)
                        assert row["budget"]["private_weights"] == 4608
                    assert bank == codec.encode(initial, private_taps=private)[0]
                counts[method] += 1
        assert not jobs
        result[name] = dict(archive=sha(path.read_bytes()), checked=dict(sorted(counts.items())))
    assert not hard
    return dict(history=observed, deployment=result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check(Path(sys.argv[1]), list(map(Path, sys.argv[2:]))), indent=2))
