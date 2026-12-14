"""Independent label-blind duplicate audit by BLAKE2b of raw CHW records."""
import argparse
from collections import Counter
from hashlib import blake2b
from itertools import combinations
import json
from pathlib import Path
import tarfile


def digest_records(path, name):
    skip = 2 if name == "c100" else 1
    batch = ["train.bin"] if skip == 2 else [f"data_batch_{i}.bin" for i in range(1,6)]
    test = "test.bin" if skip == 2 else "test_batch.bin"
    records = {}
    with tarfile.open(path,"r|gz") as archive:
        for member in archive:
            key = Path(member.name).name
            if key not in batch+[test]:
                continue
            source = archive.extractfile(member)
            records[key] = []
            for _ in range(50000 if key == "train.bin" else 10000):
                source.read(skip)  # discard prefix without interpreting labels
                image = source.read(3072)
                if len(image) != 3072:
                    raise ValueError("Bad record")
                records[key].append(blake2b(image).digest())
            if source.read(1):
                raise ValueError("Wrong length")
    return [x for k in batch for x in records[k]], records[test]


def audit(paths, manifest):
    sets = {}
    for name,path in zip(("c100","c10"),paths):
        sets[name+"_train"], sets[name+"_test"] = digest_records(path,name)
    result = {}
    for stage in ("raw","filtered"):
        counts = {k:Counter(v) for k,v in sets.items()}
        result[stage] = dict(n={k:len(v) for k,v in sets.items()},
            within={k:sum(v*(v-1)//2 for v in d.values()) for k,d in counts.items()},
            pairs={a+"+"+b:sum(v*counts[b][x] for x,v in counts[a].items())
                   for a,b in combinations(sets,2)})
        if stage == "filtered":
            break
        used = set(sets["c100_test"]) | set(sets["c10_test"])
        for domain in ("c100","c10"):
            expected = []
            for i,key in enumerate(sets[domain+"_train"]):
                if key not in used:
                    used.add(key)
                    expected.append(i)
            selected = []
            for task in manifest["tasks"].values():
                if task["dataset"] != domain:
                    continue
                for fold in ("fit","hold"):
                    selected.extend(i for group in task[fold] for i in group)
                for rep in task["support"].values():
                    if len(rep) != len(task["fit"]) or any(len(ids) != min(len(fit),500) or len(set(ids)) != len(ids) or set(ids)-set(fit) for ids,fit in zip(rep,task["fit"])):
                        raise ValueError("Supports differ from fit")
            if expected != sorted(selected):
                raise ValueError("Manifest filter mismatch")
            sets[domain+"_train"] = [sets[domain+"_train"][i] for i in selected]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("c100",type=Path)
    parser.add_argument("c10",type=Path)
    args = parser.parse_args()
    print(json.dumps(audit([args.c100,args.c10],json.loads(args.manifest.read_text())),indent=2))
