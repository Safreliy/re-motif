"""Export class-major test IDs only after a committed, explicit release record."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from audit_splits import DOC, MANIFEST_SHA, ROOT, manifest, require


def verify_freeze(commit):
    require(re.fullmatch(r"[0-9a-f]{8,40}", commit), "Expected freeze commit")
    def content(path):
        return subprocess.check_output(["git", "show", f"{commit}:docs/mosaic5/{path}"], cwd=ROOT, stderr=subprocess.PIPE)
    raw = content("freeze.md")
    require(raw == (DOC / "freeze.md").read_bytes(), "Freeze changed after commit")
    text = raw.decode("utf-8")
    require("MOSAIC-V-TEST-RELEASE" in text and MANIFEST_SHA in text, "Missing explicit release")
    require(sha256(content("splits.json")).hexdigest() == MANIFEST_SHA, "Split changed")
    require(sha256(content("protocol.md")).hexdigest() in text, "Protocol hash missing")
    for path in ("audit_confirmation.json","audit_stages.json","audit_lock.json",
                 "audit_rank.json","audit_mechanism.json"):
        require(sha256(content(path)).hexdigest() in text, f"Missing {path} lock")
    for digest in [json.loads(content("audit_stages.json"))["stages_sha256"],
                   json.loads(content("audit_lock.json"))["lock"]]:
        require(digest in text,"GPU schedule or bank lock missing")


def partition(fine, coarse, tasks, ds):
    nclass = 100 if ds == "c100" else 10
    require(len(fine) == 10000 and set(fine) == set(range(nclass)), "Test classes")
    classes = [[] for _ in range(nclass)]
    for i, c in enumerate(fine):
        classes[c].append(i)
    require(all(len(ids) == 10000//nclass for ids in classes), "Class imbalance")
    result = {}
    for name, t in tasks.items():
        if t["dataset"] != ds or t["split"] != "target":
            continue
        rows = [classes[c] for c in t["classes"]]
        if ds == "c100":
            g = int(name[1:])
            require(all(coarse[i] == g for row in rows for i in row), "Inconsistent hierarchy")
        result[name] = rows
    return result


def release(commit, archives):
    verify_freeze(commit)
    plan = manifest()
    output = {}
    for ds, path in zip(("c100", "c10"), archives, strict=True):
        with path.open("rb") as f:
            h = sha256()
            for buf in iter(lambda: f.read(2**20), b""):
                h.update(buf)
        require(h.hexdigest() == plan["sha256"][ds], "Archive digest")
        file, stride = (("cifar-100-binary/test.bin", 3074) if ds == "c100" else
                        ("cifar-10-batches-bin/test_batch.bin", 3073))
        with tarfile.open(path) as archive:
            rows = archive.extractfile(file).read()
        require(len(rows) == 10000*stride, file)
        output.update(partition(rows[stride-3073::stride], rows[::stride] if stride == 3074 else None,
                                plan["tasks"], ds))
    require(set(output) == {"c10all", *(f"c{i}" for i in range(12, 20))}, "Task coverage")
    for ds in ("c100", "c10"):
        ids = [i for t, rows in output.items() if plan["tasks"][t]["dataset"] == ds
               for row in rows for i in row]
        require(len(ids) == len(set(ids)) == (4000 if ds == "c100" else 10000), "ID coverage")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True)
    parser.add_argument("archives", type=Path, nargs=2)
    args = parser.parse_args()
    result = release(args.freeze, args.archives)
    sys.stdout.buffer.write((json.dumps(result, separators=(",", ":"), sort_keys=True)+"\n").encode())
