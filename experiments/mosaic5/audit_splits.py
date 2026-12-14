"""Independent binary reader. No use of data.py, splits.py or test labels."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import tarfile

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/mosaic5"
MANIFEST_SHA = "3d167866fd444ed7a5b9c9192da9a1fcef77504f06abc2961cf36ac525ab3b57"


def require(test, message):
    if not test:
        raise ValueError(message)


def manifest():
    raw = (DOC / "splits.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == MANIFEST_SHA, "split lock")
    return json.loads(raw)


def read(path, ds, plan):
    with open(path, "rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    require(h.hexdigest() == plan["sha256"][ds], "archive SHA")
    if ds == "c100":
        train = ["cifar-100-binary/train.bin"]
        test, stride = "cifar-100-binary/test.bin", 3074
    else:
        train = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
        test, stride = "cifar-10-batches-bin/test_batch.bin", 3073
    ids = {"train": [], "test": []}
    labels, sample = [], {}
    with tarfile.open(path) as archive:
        for split, files in (("train", train), ("test", [test])):
            h = sha256()
            for file in files:
                data = archive.extractfile(file).read()
                require(len(data) == (50000 if file.endswith("/train.bin") else 10000)*stride, file)
                for off in range(0, len(data), stride):
                    rgb = data[off+stride-3072:off+stride]
                    h.update(rgb)
                    ids[split].append(sha256(rgb).digest())
                    if split == "train":
                        i = len(labels)
                        labels.append((data[off] if stride == 3074 else 20, data[off+stride-3073]))
                        if i in (0, 1, 9999, 10000, 49999):
                            sample[i] = [list(rgb[j:j+4]) for j in (0, 1024, 2048)]
            require(h.hexdigest() == plan["audit"][ds+"/"+split]["sha256"], "pixel layout")
    return ids, labels, sample


def audit(paths):
    plan = manifest()
    iv = json.loads((ROOT / "docs/mosaic4/manifest.json").read_bytes())
    hashes, ys = {}, {}
    report = {"manifest": MANIFEST_SHA, "fixture": {}, "tasks": {}}
    for ds, path in zip(("c100", "c10"), paths):
        hashes[ds], ys[ds], sample = read(path, ds, plan)
        report["fixture"][ds] = sample
    blocked = set(hashes["c100"]["test"]) | set(hashes["c10"]["test"])
    allowed = set()
    for ds in ("c100", "c10"):
        for i, digest in enumerate(hashes[ds]["train"]):
            if digest not in blocked:
                allowed.add((ds, i))
                blocked.add(digest)
    used, support_digests = set(), {}
    require(set(plan["tasks"]) == set(iv["tasks"]), "task inventory")
    for task, t in sorted(plan["tasks"].items()):
        ds = t["dataset"]
        g = 20 if task == "c10all" else int(task[1:])
        require(ds == ("c10" if g == 20 else "c100"), task)
        phase = "source" if g < 10 else "validation" if g < 12 else "target"
        require(t["split"] == phase, task)
        old = iv["tasks"][task]
        for k in ("classes", "fit", "support"):
            require(t[k] == old[k], f"{task} IV {k}")
        nclasses = 10 if g == 20 else 5
        require(len(t["classes"]) == nclasses, task)
        common = []
        for c, fine in enumerate(t["classes"]):
            fit, hold = t["fit"][c], t["hold"][c]
            confirm = t["confirm"][c] if "confirm" in t else []
            require(hold+confirm == old["hold"][c], f"{task} hold")
            require((len(hold), len(confirm)) == {"source": (50, 0), "validation": (150, 100),
                                                 "target": (0, 0)}[phase], f"{task} hold sizes")
            for i in fit+hold+confirm:
                require((ds, i) in allowed and (ds, i) not in used, f"{task} overlap")
                require(ys[ds][i] == (g, fine), f"{task}/{i} coarse/fine")
                used.add((ds, i))
            orders = [t["support"][str(r)][c] for r in range(3)]
            for r, ids in enumerate(orders):
                prefix = f"IV/{task}/{r}/".encode()
                expected = sorted(fit, key=lambda i: sha256(prefix+str(i).encode()).digest())[:500]
                require(ids == expected and len(ids) >= 100, f"{task}/{c}/{r} support")
            common.extend(len(set(orders[r][:100]) & set(orders[s][:100]))
                          for r, s in ((0, 1), (0, 2), (1, 2)))
        report["tasks"][task] = dict(min_fit=min(map(len, t["fit"])),
                                      overlap100=[min(common), max(common)])
        support_digests[task] = [sha256(json.dumps([row[:100] for row in rows],
                                 separators=(",", ":")).encode()).hexdigest()
                                 for rows in (t["support"][str(r)] for r in range(3))]
    require(used == allowed, "clean coverage")
    report["clean"] = Counter(ds for ds, _ in used)
    report["support100_sha256"] = support_digests
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=2)
    args = parser.parse_args()
    print(json.dumps(audit(args.paths), indent=2, sort_keys=True))
