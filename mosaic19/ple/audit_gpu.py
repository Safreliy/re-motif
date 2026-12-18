"""Verify measured storage against the codec and check local vs packed L01 errors."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def audit(root):
    variants = [("",0,0),("q1",1,0),("q2",2,0),("hot",1,223170*132+2),("head",1,10000103*16+2)]
    rows = []
    for suffix,bits,extra in variants:
        path = root/f"infer_cache4{suffix}.jsonl"
        events = {v["event"]:v for v in map(json.loads,path.read_bytes().splitlines())}
        r = events["loaded"]
        args = events["start"]["args"]
        assert args["depth"]==4 and args["ple"]==bits and r["pid"]==events["partial"]["pid"]
        if not bits:
            base = r["registered_cuda"]
            assert r["ple_cpu_bytes"]==160003584*128+2
        else:
            expected = 160003584*(16*bits+2)+extra
            assert r["ple_cpu_bytes"]==0 and r["registered_cuda"]-base==expected
            if extra:
                assert events["ple"]["registered_cuda"]==expected
        rows.append([path.name,hashlib.sha256(path.read_bytes()).hexdigest(),r["pid"],bits,
                     r["registered_cuda"],r["ple_cpu_bytes"],r["registered_cuda"]-base,
                     r["allocated"],r["reserved"],r["wddm"]["dedicated"],r["wddm"]["shared"]])
    prefix = json.loads((root/"ops_ple_prefix.json").read_bytes())
    docs = {d["doc"]:d["metrics"] for d in json.loads((root/"ple_local.json").read_bytes())["docs"]}
    err = {(x["doc"],x["bits"]):abs(math.sqrt(x["error"]/x["power"])-docs[x["doc"]]["q"+str(x["bits"])]["out"])
           for x in prefix["rows"] if x["layer"]==1 and x["doc"] in docs}
    assert len(err)==12 and max(err.values())<1e-6
    print("max L01 absolute difference",max(err.values()))
    for k,v in prefix["memory"].items():
        assert v["packed_bytes"]==160003584*(int(k)*16+2)
    with Path("gpu.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["source","sha256","pid","bits","registered_cuda","ple_cpu_bytes","ple_cuda_delta",
                    "allocated","reserved","dedicated","shared"])
        w.writerows(rows)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
