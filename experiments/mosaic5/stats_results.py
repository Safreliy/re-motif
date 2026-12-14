"""Classify and audit one complete release of Mosaic V, with no model selection."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit import check
from audit_grid import paired
from audit_splits import manifest, require, MANIFEST_SHA, ROOT
from stats import matrix
from audit_stages import digest as jobs_digest, audit as check_stages

MAIN = {"static": "spatial_static", "frequency": "spatial_growth",
        "local_static": "local_static", "local_frequency": "local_growth"}
CONTROLS = {"fixed", "randomize", "free", "discrete",
            "iv_static", "iv_grow", "linear_q4", "cnn", "cnn_aug"}
TARGETS = tuple(f"c{i}" for i in range(12, 20))
EXACT = ("c12", "c15", "c19")


def verify_schedule(ids, scheduled, row):
    """Full fit: complete permutations followed by a partial permutation."""
    require(ids.ndim == 1 and len(set(ids.tolist())) == len(ids), "duplicate training ID")
    require(scheduled.shape == (row["steps"], 128) and scheduled.dtype.kind in "iu", "batch shape")
    require(sha256(scheduled.tobytes()).hexdigest() == row["sampled_id_sha"], "schedule hash")
    require(row["n_unique"] == len(ids) and row["complete_passes"] == scheduled.size//len(ids) > 0,
            "full support coverage")
    flat = scheduled.ravel()
    index = {i:j for j, i in enumerate(ids.tolist())}
    require(all(i in index for i in flat.tolist()), "outside support")
    local = np.fromiter((index[i] for i in flat.tolist()), dtype="<i8")
    require(sha256(local.tobytes()).hexdigest() == row["sampled_sha"], "local ID order hash")
    for start in range(0, flat.size, ids.size):
        chunk = flat[start:start+ids.size]
        require(np.unique(chunk).size == len(chunk), "draw with replacement in permutation")


def load(root, name, split, test, tasks, freeze=None):
    folder = root/name
    plan = json.loads((root/(name+".plan")).read_bytes())
    require(plan["deterministic"] and plan["splits"] == MANIFEST_SHA, name)
    env = json.loads((root/(name+".env.json")).read_bytes())
    require(env["deterministic"] and env["cudnn_deterministic"] and
            env["tf32"]==[False,False] and env["cublas"]==":4096:8", "numerical mode")
    lock = plan["expected_sha"]
    sealed = json.loads((root/"b50.lock.json").read_bytes())
    required = {j["source"] for j in plan["jobs"] if "source" in j}
    require(lock=={f:h for f,h in sealed.items() if f.endswith(".py") or f in required}, "plan lock mismatch")
    for filename, digest in lock.items():
        if filename.endswith(".py"):
            require(env["files"][filename]==digest, filename)
        else:
            path = (ROOT/"docs/mosaic4/raw" if filename.startswith("h01/") else root)/filename
            require(sha256(path.read_bytes()).hexdigest()==digest, filename)
    if split == "test":
        require(freeze and str(freeze).startswith(plan["freeze_commit"]) and
                len(plan["freeze_commit"]) >= 8, "wrong freeze")
        require(plan["test_sha256"] == test[1], "test labels release hash")
        stage = json.loads((root/"stages.json").read_bytes())[name]
        require(jobs_digest(plan["jobs"]) == stage["sha256"], "changed test jobs")
    else:
        require("test_sha256" not in plan, "leakage in confirm")
    expected = {j["id"]:j for j in plan["jobs"]}
    files = sorted(folder.glob("*.npz"))
    require(len(expected) == len(files) == len(plan["jobs"]) and
            set(expected) == {f.stem for f in files}, f"incomplete {name}")
    for file in files:
        job, key, y, pred, outputs, pt = check(file, tasks, split, None if test is None else test[0])
        spec = expected[job["id"]]
        for field, v in spec.items():
            require(job[field] == v, f"changed job {name} {file.name} {field}")
        with np.load(file, allow_pickle=False) as data:
            scores = data["logits"]
            require(sha256(scores.tobytes()).hexdigest() == job["logits_sha"], "logit hash")
            logits = scores.astype(np.float64)
            ce = np.mean(np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(y)), y])
            require(abs(ce-job["ce"]) < 2e-5, "cross entropy")
            if job.get("epochs"):
                verify_schedule(data["support_id"], data["sampled_id"], job)
        if "source" in job:
            require(job["source"] in lock, "source outside lock")
        m = job["method"]
        require(m in MAIN or m in CONTROLS, f"unknown method {m}")
        if m in MAIN:
            require(job["spatial"] == (not m.startswith("local_")) and
                    job["growth"] == m.endswith("frequency"), f"wrong flags {m}")
            if job.get("finish"):
                from audit_local import verify_map, bank
                verify_map(dict(job=job,path=file),bank(root/job["source"]))
        if m in ("fixed","randomize","free","discrete"):
            require(job["images"]==128*job["steps"]*(2 if m=="free" else 1), "control budget")
        if m == "discrete":
            require(job["immutable"], "discrete weight update")
        if m.startswith("iv_"):
            record = job["iv"]
            require(len(record["correct"]) == 32 and
                    record["winner"] == int(np.argmax(record["correct"])), "IV map selection")
        yield job["k"], MAIN.get(m, m), key, dict(
            job=job, hit=outputs["hard"], pred=pred, saved=pt)


def summarize(cells, tasks, k, required=None, confirm=False):
    required = set(MAIN.values()) if required is None else required
    keys = set(product(tasks, range(5), range(1 if k == 0 or tuple(tasks) == EXACT else 3)))
    require(required.issubset(cells), f"missing {required-set(cells)}")
    present = sorted(set(cells).intersection(MAIN.values()))
    for m in cells:
        require(set(cells[m]) == keys, f"missing or unexpected cells {m}")
    for key in keys:
        rows = [cells[m][key] for m in present]
        paired(*rows)
        for field in ("steps", "images", "aug", "contiguous", "finish"):
            require(len({c["job"].get(field) for c in rows}) == 1, f"unequal {field}")
    accuracies = {m: {key: 100*int(x["hit"].sum())/len(x["hit"]) for key, x in by.items()}
                  for m, by in cells.items()}
    summary = matrix(accuracies)
    for m, by in cells.items():
        a = summary["methods"][m]
        a["correct"] = sum(int(x["hit"].sum()) for x in by.values())
        a["n"] = sum(len(x["hit"]) for x in by.values())
        a["classes_pct"] = {t: (100*np.mean([by[key]["hit"].reshape(-1,
            100 if t != "c10all" else 1000) for key in sorted(keys) if key[0] == t],
            axis=(0, 2))).tolist() for t in tasks}
    for effect in summary["effects"].values():
        terms = effect["terms"]
        if len(terms) != 2:
            continue
        left = next(m for m in terms if terms[m] == 1)
        right = next(m for m in terms if terms[m] == -1)
        changed = wins = losses = n = 0
        for key in keys:
            x, y = cells[left][key], cells[right][key]
            changed += int((x["pred"] != y["pred"]).sum())
            wins += int((x["hit"] & ~y["hit"]).sum())
            losses += int((y["hit"] & ~x["hit"]).sum())
            n += len(x["pred"])
        effect.update(changed=changed, wins=wins, losses=losses, n=n)
        require(abs(effect["mean"]-100*(wins-losses)/n) < 1e-9, "paired count")
    summary["scope"] = "confirm" if confirm else "test"
    return summary


def collect(root, labels=None, freeze=None, confirm=False):
    tasks = manifest()["tasks"]
    if confirm:
        test, plans, split = None, ["q01"], "confirm"
    else:
        raw = labels.read_bytes()
        test = json.loads(raw), sha256(raw).hexdigest()
        inventory = check_stages(root)
        plans = list(json.loads((root/"stages.json").read_bytes()))
        split = "test"
    groups = defaultdict(lambda: defaultdict(dict))
    total = n = 0
    for plan in plans:
        for k, method, key, x in load(root, plan, split, test, tasks, freeze):
            if not confirm:
                require(k == int(plan[1:4]) and key[1] == int(plan[-1]), "plan key")
            domain = tasks[key[0]]["dataset"]
            cells = groups[k, domain][method]
            require(key not in cells, "duplicate job")
            cells[key] = x
            total += 1
            n += len(x["pred"])
    output = dict(jobs=total, predictions=n, plans=plans)
    if confirm:
        from audit_confirm_plan import verify
        verify(root/"b50.plan",root/"q01.plan")
        require(set(groups) == {(100,"c100")} and total == 120, "confirmation scope")
        output.update(summarize(groups[100,"c100"], ("c10","c11"), 100, confirm=True))
        return output
    require(total == inventory["total_jobs"] and n == inventory["total_predictions"], "test coverage")
    results = {}
    for (k, domain), cells in groups.items():
        require(k != 500 or domain == "c10", "C100 strict K500 must be derived from full")
        group = results.setdefault(f"K{k}" if k else "full", {})
        group[domain] = summarize(cells, TARGETS if domain == "c100" else ("c10all",), k,
                  set(MAIN.values()) | CONTROLS)
    require(set(results.get("K100", {})) == {"c100", "c10"}, "primary domains")
    if (0, "c100") in groups:
        derived = {m:{key:x for key,x in rows.items() if key[0] in EXACT}
                   for m,rows in groups[0,"c100"].items()}
        subset = summarize(derived, EXACT, 500, {"spatial_static", "spatial_growth"})
        subset["derived_from"] = "full.c100"
        results.setdefault("K500", {})["c100"] = subset
    return dict(audit=output, main=results.pop("K100"), extra=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--test", type=Path)
    ap.add_argument("--freeze")
    args = ap.parse_args()
    require((args.confirm and not args.test and not args.freeze) or (not args.confirm and args.test and args.freeze), "expected --confirm or --test and --freeze")
    if not args.confirm:
        from audit_release import verify_freeze
        verify_freeze(args.freeze)
    print(json.dumps(collect(args.root, args.test, args.freeze, args.confirm),
                     indent=2, sort_keys=True, allow_nan=False))
