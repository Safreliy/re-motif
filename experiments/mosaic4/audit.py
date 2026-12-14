"""Independent, stdlib-only CIFAR byte audit. Never parses test labels."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2] / "docs/mosaic4"
MANIFEST_SHA = "aa87ea5bb979dabbd53eff710325cae5a22b727507c4a8b94807d8c2c5f82081"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == MANIFEST_SHA, "Manifest not preregistered")
    return json.loads(raw)


def scan(path, dataset, plan, groups):
    buf = Path(path).read_bytes()
    require(sha256(buf).hexdigest() == plan["sha256"][dataset], "Archive SHA")
    is100 = dataset == "c100"
    stride = 3074 if is100 else 3073
    mapping = {}
    labels = []
    with tarfile.open(fileobj=io.BytesIO(buf)) as tar:
        names = sorted(k for k in tar.getnames() if k.endswith(".bin"))
        require(len(names) == (2 if is100 else 6), "File count")
        for split in ["train","test"]:
            key = dataset + "/" + split
            fingerprint = sha256()
            pos = 0
            for name in names:
                if ("test" in name) != (split == "test"):
                    continue
                raw = memoryview(tar.extractfile(name).read())
                require(len(raw) % stride == 0, "Truncated rows")
                for offset in range(0,len(raw),stride):
                    end = offset + stride
                    rgb = raw[end-3072:end]
                    fingerprint.update(rgb)
                    groups[sha256(rgb).digest()].append((key,pos))
                    if split == "train":
                        label = raw[end-3073]
                        coarse = raw[offset] if is100 else 20
                        require(mapping.setdefault(label,coarse) == coarse, "Class hierarchy")
                        labels.append(label)
                    pos += 1
            require(pos == (50000 if split == "train" else 10000), "Image count")
            require(fingerprint.hexdigest()==plan["audit"][key]["sha256"], "Channel/order mismatch")
    require(Counter(labels)=={i:50000//len(mapping) for i in range(len(mapping))}, "Label balance")
    return labels, mapping


def audit(plan, paths):
    groups = defaultdict(list)
    tables = {ds:scan(path,ds,plan,groups) for ds,path in zip(("c100","c10"),paths)}
    bad = defaultdict(set)
    duplicates = []
    for h, ids in groups.items():
        if len(ids) == 1:
            continue
        duplicates.append(dict(sha256=h.hex(), ids=ids))
        discard = ids if any(key.endswith("/test") for key,_ in ids) else ids[1:]
        for key,i in discard:
            if key.endswith("/train"):
                bad[key.split("/")[0]].add(i)
    def group_id(key, i):
        if key != "c100/train":
            return key
        labels, mapping = tables["c100"]
        g = mapping[labels[i]]
        return key + ("/source" if g<10 else "/validation" if g<12 else "/target")

    names = ["c100/train/source","c100/train/validation","c100/train/target",
             "c10/train","c100/test","c10/test"]
    crosses = {}
    for stage in ["before","after"]:
        hashes = {k:set() for k in names}
        sizes = Counter()
        for h, ids in groups.items():
            for key,i in ids:
                if stage=="after" and key.endswith("/train") and i in bad[key.split("/")[0]]:
                    continue
                label = group_id(key, i)
                hashes[label].add(h)
                sizes[label] += 1
        crosses[stage] = dict(rows=dict(sizes), within_excess={k:sizes[k]-len(hashes[k]) for k in names},
                             between_unique={a+" "+b:len(hashes[a]&hashes[b]) for a,b in combinations(names,2)})
    require(crosses["after"]["rows"]["c10/test"]==10000, "Truncated C10 test")
    require(not any(n for key,n in crosses["after"]["between_unique"].items() if "/train" in key),
            "Exact duplicate survived")
    seen = defaultdict(set)
    summary = {}
    for num in range(21):
        task = f"c{num:02}" if num<20 else "c10all"
        ds = "c100" if num<20 else "c10"
        t = plan["tasks"][task]
        labels, mapping = tables[ds]
        classes = sorted(c for c in mapping if mapping[c] == num)
        split,n = ("source",50) if num<10 else ("validation",250) if num<12 else ("target",0)
        require((t["dataset"], t["classes"],t["split"]) == (ds,classes,split), task)
        counts = {}
        for row,c in enumerate(classes):
            fit,hold = t["fit"][row],t["hold"][row]
            require(len(hold)==n and len(fit)>=100, "Partition size")
            for i in fit+hold:
                require(i not in seen[ds] and i not in bad[ds] and labels[i]==c, f"Leakage {task}/{i}")
                seen[ds].add(i)
            for r in "012":
                support = t["support"][r][row]
                require(len(support)==len(set(support))==min(500,len(fit)) and set(support)<=set(fit), "Support")
            counts[c] = len(fit)
        overlaps = {}
        for k in (20,100):
            supports = [{i for row in t["support"][r] for i in row[:k]} for r in "012"]
            overlaps[k] = [len(a&b) for a,b in combinations(supports,2)]
        summary[task] = dict(fit=counts,hold_per_class=n,support_pair_overlap=overlaps)
    for ds in ("c100","c10"):
        require(seen[ds] == set(range(50000))-bad[ds], "Incomplete train partition")
        require(len(bad[ds])==plan["audit"][ds+"/train"]["excluded"], "Exclusions")
    return dict(manifest=MANIFEST_SHA,crosses=crosses,duplicates=duplicates,train_excluded={k:sorted(v) for k,v in bad.items()},
                tasks=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs=2, type=Path)
    parser.add_argument("--manifest", default=ROOT/"manifest.json", type=Path)
    opts = parser.parse_args()
    print(json.dumps(audit(manifest(opts.manifest),opts.archives),indent=2))
