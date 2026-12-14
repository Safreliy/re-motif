"""Audit a catalog of hard-model archives. Does not require PyTorch or datasets.

For independent verification, pass --runs with unpacked raw JSON and NPZ.
A checked digest and encoding do not count as replayed predictions.
"""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import zipfile

DOCS=Path(__file__).resolve().parents[2]/"docs"/"mosaic5"


def digest(raw):
    return sha256(raw).hexdigest()


def inventory(archive,runs):
    with zipfile.ZipFile(archive) as src:
        rows=json.loads(src.read("index.json"))
        keys={"index.json"}
        index={}
        for row in rows:
            name=row["raw"]
            assert name==Path(name).name==row["meta"]["id"]+".json" and name not in index
            if runs:
                path=runs/archive.stem/name
                assert json.loads(path.read_bytes())==row["meta"],path
                assert digest(path.with_suffix(".npz").read_bytes())==row["meta"]["npz_sha"],path
            for kind in ("bank","task"):
                filename=row[kind]+"."+kind
                if filename not in keys:
                    data=src.read(filename)
                    assert digest(data)==row[kind]
                    if kind=="task" and data[:4]==b"MT51":
                        assert data[5:21]==bytes.fromhex(row["bank"])[:16]
                    keys.add(filename)
                assert 8*src.getinfo(filename).file_size==row["budget"][kind]
            index[name]=row["meta"]
        assert keys==set(src.namelist()) and len(keys)==len(src.namelist())
        stored=sum(src.getinfo(k).file_size for k in keys if k!="index.json")
        assert stored==sum(len(src.read(k)) for k in keys if k!="index.json")
    return index,stored


def checks(files,index,signature,covered=None):
    counts=defaultdict(Counter)
    seen=set()
    logs=[]
    for file in sorted(files):
        payload=file.read_bytes()
        obj=json.loads(payload)
        assert obj["archive"]==signature,file
        assert obj["inputs"]==sum(m["n"] for m in obj["models"])
        assert obj["changed"]==sum(m["changed"] for m in obj["models"])
        logs.append(dict(log=file.name,sha256=digest(payload)))
        for m in obj["models"]:
            key=m["raw"]
            assert key not in seen,(file,key)
            seen.add(key)
            ref=index[key]
            assert m["n"]==ref["n"] and m["changed"]==len(m["mismatch"])
            assert abs(m["correct"]-ref["correct"])<=m["changed"]
            assert 0<=m["max_abs"]<float("inf")
            if "truth" in (m["mismatch"] or [{}])[0]:
                diff=0
                for item in m["mismatch"]:
                    old,new=(item["original"],item["replay"]) if "original" in item else (item["gpu"],item["cpu"])
                    assert old!=new
                    diff+=(new==item["truth"])-(old==item["truth"])
                assert diff==m["correct"]-ref["correct"]
            for c in (counts["all"],counts[ref["method"]]):
                c.update(models=1,inputs=m["n"],changed=m["changed"],correct_delta=m["correct"]-ref["correct"])
                c["max_abs"]=max(c["max_abs"],m["max_abs"])
                if "exact" in m:
                    c["exact_logits"]+=int(m["exact"])
    if covered is not None:
        covered.update(seen)
    complete=len(index)==len(seen)
    summary=dict(counts["all"])
    if not summary:
        summary={"models":0,"inputs":0,"changed":0}
    return dict(logs=logs,complete=complete,status="full" if complete else "subset" if seen else "not_run",summary=summary,
                methods={k:dict(v) for k,v in sorted(counts.items()) if k!="all"})


def manifest(folder,cpu,gpu,runs=None):
    plans={}
    for path in sorted(folder.glob("*.zip")):
        signature=digest(path.read_bytes())
        index,stored=inventory(path,runs)
        on_cpu,on_gpu=set(),set()
        plans[path.stem]=dict(sha256=signature,bytes=path.stat().st_size,
            stream_bytes=stored,models=len(index),inputs=sum(m["n"] for m in index.values()),
            decoding={"models":len(index),"status":"all_at_export",
                      "check":"exact hard map and kernels for MB51 or NM4 decode and prepare"},
            streams_verified=True,raw_verified=bool(runs),
            cpu=checks(cpu.glob(path.stem+"*.json"),index,signature,on_cpu),
            gpu=checks(gpu.glob(path.stem+"*.json"),index,signature,on_gpu))
        parts={"both":on_cpu&on_gpu, "cpu_only":on_cpu-on_gpu, "gpu_only":on_gpu-on_cpu,
               "neither":set(index)-(on_cpu|on_gpu)}
        assert sum(map(len,parts.values()))==len(index)
        plans[path.stem]["coverage"]={
            group:dict(models=len(keys),inputs=sum(index[k]["n"] for k in keys))
            for group,keys in parts.items()
        }
    assert plans
    return dict(plans=plans,bytes=sum(p["bytes"] for p in plans.values()),
                models=sum(p["models"] for p in plans.values()),
                inputs=sum(p["inputs"] for p in plans.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=DOCS/"codec")
    parser.add_argument("--cpu",type=Path,default=DOCS/"codec-cpu")
    parser.add_argument("--gpu",type=Path,default=DOCS/"codec-gpu")
    parser.add_argument("--runs",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    record=manifest(args.folder,args.cpu,args.gpu,args.runs)
    dest=args.folder/"manifest.json"
    if args.verify:
        assert json.loads(dest.read_bytes())==record
    else:
        dest.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("plans",len(record["plans"]),{k:v for k,v in record.items() if k!="plans"})
