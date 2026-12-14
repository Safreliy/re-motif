"""Check hard map hashes and pairing without reading any labels or predictions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from model_window_audit import mode


def audit(root, plans, split, on_map=None):
    by_group = defaultdict(list)
    paired = {}
    specs = {}
    seen = set()
    for plan in plans:
        for job in json.loads((root / (plan + ".plan")).read_bytes())["jobs"]:
            if job.get("finish") not in ("modal", "last"):
                continue
            assert job["split"] == split
            f = root / plan / job["id"]
            meta = json.loads(f.with_suffix(".json").read_bytes())
            assert all(meta[k] == v for k, v in job.items())
            key = (job["task"], job["bank"], job["support"], job["k"])
            identifier = (plan, job["method"], *key)
            assert identifier not in seen
            seen.add(identifier)
            with np.load(f.with_suffix(".npz")) as data:
                history = data["route_history"]
                pair = tuple(meta[k] for k in ("head_sha", "sampled_sha", "aug_sha")) + (
                    data["support_id"].tobytes(), data["example_id"].tobytes())
                assert paired.setdefault(key, pair) == pair
            name = job["source"]
            if name not in specs:
                specs[name] = torch.load(root / name, map_location="cpu", weights_only=True)["hard"]
            spec = dict(specs[name], tasks=1)
            n = 16 + sum(map(len, spec["defs"]))
            assert spec["growth"] == job["growth"] and spec["spatial"] == job["spatial"]
            steps = job["steps"]
            window = meta["window"]
            assert window["mode"] == job["finish"]
            assert (window["start"], window["stop"]) == (steps // 2 + 1, 3 * steps // 4)
            assert history.shape == (steps // 4, 6, spec["width"], 4)
            assert history.min() >= 0 and history.max() < n
            winner, ties = mode(history, n)
            disagreement = (winner != history[-1]).mean()
            assert abs(window["modal_disagreement"] - disagreement) < 1e-6
            ids = winner if job["finish"] == "modal" else history[-1]
            payload = json.dumps(dict(spec, ids=ids.tolist()), sort_keys=True).encode()
            assert hashlib.sha256(payload).hexdigest() == meta["map_sha"]
            if on_map is not None:
                on_map(job, specs[name], dict(spec, ids=ids.tolist()))
            group = job["method"], job["k"], job["finish"], job["steps"], spec["width"], spec.get("pyramid", False)
            group += ("c10" if job["task"] == "c10all" else "c100",)
            by_group[group].append(dict(slots=ids.size, ties=int(ties.sum()),
                                        last_vs_mode=int((winner != history[-1]).sum()),
                                        changed=int((history != history[:1]).any(axis=0).sum()),
                                        grown=int((ids >= 16).sum())))
    assert seen
    return dict(split=split, plans=plans, maps=len(seen), paired=len(paired), sources=len(specs),
                methods=[dict(method=m, k=k, finish=f, steps=s, width=w, pyramid=p, maps=len(rows),
                              **({"dataset":domain} if split == "test" else {}),
                              **{key:sum(r[key] for r in rows) for key in rows[0]})
                         for (m, k, f, s, w, p, domain), rows in sorted(by_group.items())])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plans", nargs="+")
    p.add_argument("--split", default="validation", choices=["validation", "confirm", "test"])
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.root, args.plans, args.split), indent=2))
