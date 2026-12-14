"""After a committed freeze, emit official test indices in class-major order."""
from hashlib import sha256
from pathlib import Path
import argparse
import io
import json
import re
import subprocess
import tarfile

from audit import MANIFEST_SHA, ROOT, manifest, require


def frozen(commit):
    require(re.fullmatch("[a-f0-9]{7,40}",commit), "Expected git commit ID")
    path = "docs/mosaic4/freeze.md"
    text = subprocess.check_output(["git","show",f"{commit}:{path}"],cwd=ROOT).decode()
    require(text==(ROOT/"freeze.md").read_text(), "Freeze must match committed file")
    require("IV-TEST-RELEASE" in text and MANIFEST_SHA in text, "Release not recorded")


def classes(path, ds, plan):
    buf = Path(path).read_bytes()
    require(sha256(buf).hexdigest()==plan["sha256"][ds], "Invalid archive")
    key,stride = (("cifar-100-binary/test.bin",3074) if ds=="c100"
                  else ("cifar-10-batches-bin/test_batch.bin",3073))
    with tarfile.open(fileobj=io.BytesIO(buf)) as tar:
        rows = tar.extractfile(key).read()
    require(len(rows)==10000*stride, "Test size")
    fine = rows[stride-3073::stride]
    result = {i:[] for i in range(int(ds[1:]))}
    for i,c in enumerate(fine):
        result[c].append(i)
    require(all(len(v)==10000//len(result) for v in result.values()), "Class balance")
    if ds=="c100":
        coarse = rows[::stride]
        for name,t in plan["tasks"].items():
            if t["dataset"]==ds:
                for c in t["classes"]:
                    require(all(coarse[i]==int(name[1:]) for i in result[c]), "Class hierarchy")
    return result


def release(commit,archives):
    frozen(commit)
    plan = manifest(ROOT/"manifest.json")
    by_class = {ds:classes(path,ds,plan) for ds,path in zip(("c100","c10"),archives)}
    test = {name:[by_class[t["dataset"]][c] for c in t["classes"]]
            for name,t in plan["tasks"].items() if t["split"]=="target"}
    require(len(test)==9 and sum(len(r) for rows in test.values() for r in rows)==14000, "Incomplete test")
    return test


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",required=True)
    parser.add_argument("archives",nargs=2)
    args = parser.parse_args()
    print(json.dumps(release(args.freeze,args.archives),sort_keys=True,separators=(",",":")))
