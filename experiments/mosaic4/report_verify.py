"""Verify the standalone report against run ledgers using only Python's standard library.

The class-wise query order is public in test.json. This check decodes prediction
indices and prices without calling the trainer, renderer or statistical routines.
It does not replace the CIFAR archive checks or rerun confidence resampling.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


def digest(data):
    return sha256(data).hexdigest()


def require(value, detail):
    if not value:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def close(a,b):
    require(abs(a-b)<1e-7,(a,b))


def verify(html,root):
    raw=html.read_bytes()
    data=json.JSONDecoder().raw_decode(raw.decode("utf-8").split("const dataset=",1)[1])[0]
    stats=data["stats"]
    require(stats["split"]=="test","Expected test summary")
    require(digest((root/"manifest.json").read_bytes())==stats["manifest"],"Data manifest")
    labels={t:bytes(i for i,items in enumerate(groups) for _ in items)
            for t,groups in load(root/"test.json").items()}
    archive=root/"report-test"
    index=archive/"manifest.csv"
    require(digest(index.read_bytes())==data["archive"]["manifest_sha256"],"Model manifest")
    require(digest((archive/"models.zip").read_bytes())==data["archive"]["archive_sha256"],"Archive")
    with ZipFile(archive/"models.zip") as z:
        sizes={n:len(z.read(n)) for n in z.namelist() if n.endswith(".nm4") and
               Path(n).stem==digest(z.read(n))}
        require(len(sizes)==len(z.namelist()),"Archive model hashes")
    with index.open(encoding="utf-8",newline="") as f:
        entries=list(csv.DictReader(f))
    lookup={(r["raw_file"],int(r["raw_line"])):r for r in entries}
    require(len(lookup)==len(entries)==stats["records"],"Manifest keys")
    records,groups,tasks={},defaultdict(list),defaultdict(list)
    hashes=[]
    n=archived=0
    for path in sorted((root/"raw").glob("t[1-5]??.jsonl")):
        with path.open(encoding="utf-8") as rows:
            for line,stream in enumerate(rows,1):
                row=json.loads(stream)
                price=lookup.pop((path.name,line))
                m,t,k,s,r=key=tuple(row[i] for i in ("method","task","k","seed","support"))
                require(tuple(price[i] for i in ("method","task","k","seed","support"))==
                        tuple(map(str,key)),key)
                pred=bytes(row["pred"])
                truth=labels[t]
                require(row["split"]=="test" and len(pred)==len(truth)==row["n"],key)
                require(max(pred)<=max(truth),key)
                correct=sum(a==b for a,b in zip(pred,truth))
                require(correct==row["correct"]==int(price["reference_correct"]),key)
                h=digest(pred)
                require(price["official_pred_sha256"]==h and price["checkpoint_sha256"]==row["sha256"],key)
                hashes.append((key,h))
                if price["status"]=="archived":
                    archived+=1
                    for prefix in ("task","shared"):
                        name=price[prefix+"_path"]
                        require(sizes.get(name,0)==int(price[prefix+"_bytes"]),key)
                        require(not name or Path(name).stem==price[prefix+"_sha"],key)
                n+=len(pred)
                ds="c10" if t=="c10all" else "c100"
                score=100*correct/len(truth)
                require(key not in records,key)
                records[key]=score
                groups[ds,k,m].append((score,int(price["shared_bytes"])*8,int(price["task_bytes"])*8))
                tasks[t,k,m].append(score)
    require(not lookup and n==stats["predictions"],"Query coverage")
    require(digest(json.dumps(sorted(hashes)).encode())==stats["predictions_sha"],"Index of predictions")
    require(archived==data["archive"]["total"]["runs"],"Archive coverage")
    for item in stats["methods"]:
        values=groups.pop((item["dataset"],item["k"],item["method"]))
        require(len(values)==item["n"]==item["bits"]["priced"],"Method coverage")
        close(mean(v[0] for v in values),item["mean"])
        for count in (1,16,100):
            close(mean(t+s/count for _,s,t in values),item["bits"]["n"+str(count)])
    for item in stats["tasks"]:
        v=tasks.pop((item["task"],item["k"],item["method"]))
        require(item["n"]==len(v),"Task count")
        close(mean(v),item["mean"])
    require(not groups and not tasks,"Unreported scores")
    for item in stats["pairs"]:
        methods=item["a"],item["b"]
        subset=item["axes"]
        def score(m,t,s,r):
            return records[m,t,item["k"],s,r]
        diffs=[score(methods[0],t,s,r)-score(methods[1],t,s,r)
               for t in subset[0] for s in subset[1] for r in subset[2]]
        require(len(diffs)==item["n"],methods)
        close(mean(diffs),item["mean"])
    for section in ("methods","pairs","tasks","factorial"):
        expected=[]
        for part in ("confirmation","extensions"):
            expected.extend(load(root/("stats_"+part+".json"))[section])
        key=lambda x:json.dumps(x,sort_keys=True)
        require(sorted(map(key,expected))==sorted(map(key,stats[section])),section)
    return dict(report_sha256=digest(raw),runs=len(records),predictions=n,archived=archived,
                streams=len(sizes),**{k:len(stats[k]) for k in ("methods","pairs","tasks","factorial")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html",type=Path,default=Path("REPORT-MOSAIC-4.html"))
    parser.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    options=parser.parse_args()
    print(json.dumps(verify(options.html,options.docs),sort_keys=True,indent=2))

