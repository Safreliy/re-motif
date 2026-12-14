"""Verify historical freeze bytes, complete key sets and a fresh reproduction only."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

from audit import require,ROOT,manifest
from audit_confirm import PAIRS, settings
from stats import key,records,test_indices,check


def historical():
    def git(ref,filename):
        return subprocess.check_output(["git","show",ref+":"+filename],cwd=ROOT)
    ledger = git("805de88","docs/mosaic4/freeze.sha256")
    digest = sha256(ledger).hexdigest()
    require(digest=="e767d239b3b73a9366bd13b44db5543189e5953ca0b5fafb49ae564e18987268","Ledger")
    require(ledger==(ROOT/"freeze.sha256").read_bytes().replace(b"\r\n",b"\n"),"Current ledger")
    hashes = {}
    for line in ledger.decode().splitlines():
        h,name = line.split()
        if name.endswith(".pt"):
            data = git("5f1028f","docs/mosaic4/raw/"+name)
        elif name=="manifest.json":
            data = git("805de88","docs/mosaic4/"+name)
        else:
            rev = "2e63ff7" if name in {"search.py","library.py","graph.py","graph_modes.py"} else (
                "f3a7d51" if name=="data.py" else "5f1028f")
            data = git(rev,"experiments/mosaic4/"+name)
        require(sha256(data).hexdigest()==h, "Historical "+name)
        hashes[name]=h
    test = git("970e2c05","docs/mosaic4/test.json")
    require(test==(ROOT/"test.json").read_bytes().replace(b"\r\n",b"\n"),"Test indices")
    require(len(hashes)==31,"Freeze size")
    return hashes,dict(freeze_sha=digest,verified=len(hashes),test_sha=sha256(test).hexdigest())


def indexed(rows, identity, grid):
    out={}
    for row in rows:
        ident=identity(row)
        require(ident not in out and ident in grid, f"Duplicate/unexpected {ident}")
        out[ident]=row
    require(out.keys()==grid, f"Missing {len(grid-out.keys())} keys")
    return out


def compare(original, replay, hashes, stages=None):
    plan=manifest(ROOT/"manifest.json")
    labels=test_indices(ROOT/"test.json",plan)
    validation=json.loads((ROOT/"validation_source.json").read_text())
    fits=set(product(("dag","spatial"),range(5),(True,False)))
    grid=set(product(PAIRS,labels,(100,20),range(5),range(3)))
    def load(rows):
        sources=indexed((r for r in rows if r["method"]=="source"), lambda r:(r["config"]["mode"],r["seed"],r["config"]["grow"]),fits)
        outputs=indexed((r for r in rows if r["method"]!="source"),key,grid)
        return sources,outputs
    base,old=load(original)
    new,fresh=load(replay)
    changes=[]
    times=Counter()
    mismatches=Counter()
    for ident in sorted(fits):
        a,b=base[ident],new[ident]
        require(a["sha256"]==hashes[a["checkpoint"]],"Source digest")
        require(a["config"]==b["config"] and a["method"]==b["method"]=="source","Source settings")
        times["sources"]+=b["seconds"]
        for field in ("log","sha256"):
            if a[field]!=b[field]:
                mismatches["source_"+field]+=1
                changes.append([*ident,field])
    for ident in sorted(grid):
        a,b=old[ident],fresh[ident]
        settings(a,plan,validation)
        for row in (a,b):
            check(row,plan,"test",labels)
        for field in ("adapt","mode","split","n"):
            require(a[field]==b[field],field)
        src = new[a["mode"],a["seed"],a["method"].endswith("_grow")]
        require(b["source"]==src["checkpoint"],"Wrong replay source")
        require(a["log"]["counts"]==b["log"]["counts"],"Support")
        times["K"+str(a["k"])]+=b["seconds"]
        differences=dict(held_scores=sum(x!=y for x,y in zip(a["log"]["correct"],b["log"]["correct"],strict=True)),
                         winner=int(a["log"]["winner"]!=b["log"]["winner"]),
                         checkpoint=int(a["sha256"]!=b["sha256"]),
                         predictions=sum(x!=y for x,y in zip(a["pred"],b["pred"],strict=True)),
                         correct_count=int(a["correct"]!=b["correct"]))
        mismatches.update(differences)
        if any(differences.values()):
            changes.append([*ident,differences])
    comparison = dict(sources=len(fits),adaptations=len(grid),inner_scores=32*len(grid),
                predictions=sum(r["n"] for r in old.values()),mismatches=mismatches,
                changed=changes,replay_seconds=times)


    if stages is not None:
        comparison.update(verify_stages(original,replay,stages))
    return comparison


def canonical(value):
    encoded = json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def verify_stages(original,replay,stages):
    ids={r["checkpoint"] for r in original}
    require(len(ids)==1100,"Unique checkpoint IDs")
    old,new = [indexed(rows,lambda r:r["checkpoint"],ids) for rows in (original,replay)]
    ledger = indexed(stages,lambda r:r["id"],ids)
    count,changes = Counter(), Counter()
    offsets={}
    for name,item in sorted(ledger.items()):
        pair = old[name],new[name]
        require(item["sha256"]==[r["sha256"] for r in pair],"Checkpoint bytes")
        source = pair[0]["method"]=="source"
        fields = {"lib","w","log"} if source else {"lib","w","map","head","scores","winner","pred"}
        require(set(item["fields"])==fields, "Stages")
        for i,row in enumerate(pair):
            values = dict(log=row["log"]) if source else dict(
                pred=row["pred"],scores=row["log"]["correct"],winner=row["log"]["winner"])
            for field,value in values.items():
                require(canonical(value)==item["fields"][field][i],"Canonical "+field)
            if not source:
                donor = ledger[row["source"]]["fields"]
                for field in ("lib","w"):
                    require(item["fields"][field][i]==donor[field][i],"Unfrozen "+field)
        actual=[]
        for field in sorted(fields):
            left,right=item["fields"][field]
            require(len(bytes.fromhex(left))==len(bytes.fromhex(right))==32, "SHA-256")
            stage = ("source_" if source else "target_")+field
            count[stage]+=1
            if left!=right:
                actual.append(field)
                changes[stage]+=1
        require(actual==sorted(item["differences"]),"Stage discrepancy")
        if actual:
            offsets[name]=actual
    return dict(stage_counts=dict(count),stage_changes=dict(changes),affected=offsets)


def stage_records(path):
    if path.is_dir():
        files = sorted(path.glob("[0-9]*.json"))
        require([f.name for f in files]==[f"{i:05d}.json" for i in range(1100)], "Stage files")
        return records(files)
    return records([path])


def verify_run(path, hashes, result):
    recap=json.loads((path/"prefix.json").read_text())
    windows=json.loads((path/"windows.json").read_text())
    names=["f01","h01","t100","t200"]
    inputs={k:v for k,v in hashes.items() if not k.endswith(".pt")}
    inputs["test.json"]=result["test_sha"]
    for n in names:
        file=path.parent/(n+".plan")
        inputs[file.name]=sha256(file.read_bytes()).hexdigest()
    require(inputs==recap["inputs"],"Replay inputs")
    require(recap["windows"]==windows and [w["name"] for w in windows]==names,"Replay windows")
    require(all(w["end"]>w["start"] for w in windows),"Replay time")
    require(recap["records"]==1100 and recap["answers"]==result["predictions"],"Replay counts")
    require(recap["pt_identical"]==1100-result["mismatches"]["checkpoint"]-
            result["mismatches"]["source_sha256"],"Replay checkpoint count")
    require(bool(recap["content_diffs"])==bool(result["affected"]),"Content differences")
    result.update(verified_inputs=len(inputs),pt_identical=recap["pt_identical"],
                  window_seconds={w["name"]:w["end"]-w["start"] for w in windows})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",nargs=4,type=Path)
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--stages",type=Path)
    args=parser.parse_args()
    hashes,result=historical()
    if args.original or args.replay or args.stages:
        require(args.original and args.replay and args.stages,"Need original, replay and stages")
        result.update(compare(list(records(args.original)),list(records([args.replay])),hashes,
                              stage_records(args.stages)))
        if args.stages.is_dir():
            verify_run(args.stages, hashes, result)
    print(json.dumps(result,indent=2))
