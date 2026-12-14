"""Validate disjoint complete repeat logs against the archived CPU predictions."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path


def verify(archive, inputs):
    fields=("method","task","k","seed","support")
    def key(row):
        return tuple(str(row[k]) for k in fields)
    observed={}
    for path in inputs:
        package=json.loads(path.read_text())
        assert package["runs"]==len(package["verified"])
        assert package["n"]==sum(r["n"] for r in package["verified"])
        for row in package["verified"]:
            k=key(row)
            if k in observed:
                raise ValueError(f"Duplicate result for {k}")
            observed[k]=row
    digest=sha256()
    by_method={}
    total=Counter()
    with (archive/"manifest.csv").open(newline="") as src:
        for item in csv.DictReader(src):
            if item["status"]!="archived":
                continue
            k=key(item)
            record=observed.pop(k)
            assert record["sha256"]==item["predictions_sha256"]
            assert int(item["n"])==record["n"]
            assert int(item["disagree"])==record["disagree"]
            for acc in (total,by_method.setdefault(k[0],Counter())):
                acc.update(n=record["n"],runs=1,diff_rtx=record["disagree"])
            digest.update(("\t".join(k)+"\t"+record["sha256"]+"\n").encode("ascii"))
    assert not observed and total["n"]
    return dict(total=total,methods=by_method,index_sha256=digest.hexdigest(),
                archive_sha256=sha256((archive/"models.zip").read_bytes()).hexdigest(),
                manifest_sha256=sha256((archive/"manifest.csv").read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path,nargs="+")
    parser.add_argument("--archive",type=Path,default=Path("docs/mosaic4/report-test"))
    args=parser.parse_args()
    print(json.dumps(verify(args.archive,args.inputs),indent=2,sort_keys=True))
