"""Check packed model predictions directly against the original image files."""
from pathlib import Path
from hashlib import sha256
import argparse
from fnmatch import fnmatch
import gzip
import json
import numpy as np
if __package__:
    from .export import pack, unpack, predict, compile_graph, image_input, count
    from .data import idhash, load, classes
else:
    from export import pack, unpack, predict, compile_graph, image_input, count
    from data import idhash, load, classes


def read(path):
    return json.loads(path.read_bytes())


def reproduce(dataset_dir, row, packed, model, *, official=False):
    split = "test" if row["phase"] == "test" else "val"
    if split == "test" and not official:
        raise ValueError("Pass --official after the freeze to read the test set")
    raw, y, ids = load(dataset_dir, row["dataset"], max(row["task"], 0), split)
    if idhash(ids) != row["query"]["ids_hash"]:
        raise ValueError("Query set differs")
    x = image_input(raw, packed["W"])
    graph = compile_graph(packed)
    scores = np.vstack([predict(graph, x[i:i+256]) for i in range(0, len(x), 256)])
    pred = scores.argmax(1)
    cm = np.zeros((packed["C"],)*2, dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    e = model.get("examples") or []
    err = None
    if e:
        j = np.searchsorted(ids, [z["id"] for z in e])
        np.testing.assert_array_equal(ids[j], [z["id"] for z in e])
        np.testing.assert_array_equal(y[j], [z["y"] for z in e])
        np.testing.assert_allclose(x[j], [z["x"] for z in e], atol=2e-6)
        err = float(np.abs(scores[j]-[z["logits"] for z in e]).max())
    if model["id"] != row["id"]:
        raise ValueError("Mismatched IDs")
    digest = sha256(pred.astype("u1").tobytes()).hexdigest()
    audit = dict(id=row["id"], n=len(ids), correct=int(np.trace(cm)), example_count=len(e),
                 example_error=err, pred_hash=digest, match_hash=digest==row["pred_hash"],
                 match_cm=cm.tolist()==row["cm"], match_correct=int(np.trace(cm))==row["correct"])
    return audit, (raw, y, ids, x, scores)


def group(dataset_dir, pairs, *, official=False):
    rows, models = zip(*pairs)
    for r, m in pairs:
        m["class_ids"] = list(classes(dataset_dir, r["dataset"], max(r["task"], 0)))
    payload = pack(models)
    restored = unpack(payload)
    if pack(restored) != payload:
        raise ValueError("Binary roundtrip")
    checks = [reproduce(dataset_dir, r, d, m, official=official)[0]
              for r, d, m in zip(rows, restored, models)]
    return payload, dict(sha256=sha256(payload).hexdigest(), bits=count(models[0], len(models)),
                         tasks=checks)


def logs(folder, pattern="*.json"):
    if (folder/"logs.jsonl.gz").is_file():
        with gzip.open(folder/"logs.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                r = json.loads(line)
                if fnmatch(r["id"]+".json", pattern):
                    yield r
    else:
        for p in sorted((folder/"logs").glob(pattern)):
            yield read(p)


def maps(folder, pattern="*.json"):
    if (folder/"models.jsonl.gz").is_file():
        rows={r["id"]:r for r in logs(folder,pattern)}
        with gzip.open(folder/"models.jsonl.gz", "rt", encoding="utf8") as stream:
            for line in stream:
                m = json.loads(line)
                if fnmatch(m["id"]+".json", pattern):
                    yield rows.pop(m["id"]), m
        missing = [r["id"] for r in rows.values() if r.get("model")]
        if missing:
            raise ValueError("Missing maps: "+str(missing[:5]))
    else:
        for r in logs(folder,pattern):
            if r.get("model"):
                yield r, read(folder/"models"/r["model"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("data", type=Path)
    a.add_argument("folder", type=Path, help="contains logs and models")
    a.add_argument("out", type=Path)
    a.add_argument("--official", action="store_true")
    a.add_argument("--pattern", default="*.json")
    opts = a.parse_args()
    bundles = {}
    for r,m in maps(opts.folder, opts.pattern):
        if "routes" not in m:
            continue
        bundles.setdefault(r["config"]["id"], []).append((r, m))
    if not bundles:
        raise ValueError("No exported maps")
    opts.out.mkdir(exist_ok=True, parents=True)
    result = {}
    for key, pairs in bundles.items():
        payload, result[key] = group(opts.data, pairs, official=opts.official)
        (opts.out/(key+".nm3")).write_bytes(payload)
    (opts.out/"manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    audit = [t for b in result.values() for t in b["tasks"]]
    print(len(result), "libraries", len(audit), "maps", sum(t["n"] for t in audit), "predictions")
    print("max saved example error", max((t["example_error"] for t in audit if t["example_count"]), default=None))
    for k in ("match_hash", "match_cm", "match_correct"):
        print(k, sum(t[k] for t in audit), "/", len(audit))
    if not all(t["match_hash"] and t["match_cm"] and t["match_correct"] and (t["example_error"] or 0)<1e-3
               for t in audit):
        raise SystemExit("Inspect differences in manifest.json")


if __name__ == "__main__":
    main()
