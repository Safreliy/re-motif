"""Recompute CPU model-development updates from complete raw cells, separate from GPU."""
import argparse
import gzip
import json
from pathlib import Path

if __package__:
    from .cpu_ledger import ledger
else:
    from cpu_ledger import ledger


def extra(root):
    def rows(folder,pattern,count):
        files = sorted((root/folder).glob(pattern))
        if len(files)!=count:
            raise ValueError(f"expected {count} entries in {folder}/{pattern}, got {len(files)}")
        for f in files:
            yield json.loads(gzip.decompress(f.read_bytes()))

    result = {"first":ledger(root)["total"]}
    def group(name,records,t,iterations):
        values = list(records)
        assert all(r["steps"]==iterations for r in values)
        n = sum(r["steps"] for r in values)
        result[name] = dict(runs=len(values),updates=n,task_updates=n*t,
                            seconds=sum(r["elapsed"] for r in values))

    for folder in ("switches","skip"):
        group(folder,(r for d in rows(folder,"*.json.gz" if folder=="switches" else "skip-*.json.gz",24)
                      for r in d["runs"].values()),4,200)
    group("address_heads",(r for d in rows("address-head","heads-*.json.gz",24)
          for r in d["records"].values() if r["mode"]!="fixed" or r["hl"]),4,200)
    group("local_ste",rows("local-ste","val-*.json.gz",10),4,200)

    for folder,count,t in (("episodes",24,8),("episode-val",30,12)):
        src = list(rows(folder,"source-*.json.gz",count))
        assert all((v["steps_map"],v["steps_library"])==(1440,72) for v in src)
        n_map = sum(v["steps_map"] for v in src)
        n_lib = sum(v["steps_library"] for v in src)
        result[folder+"_source"] = dict(runs=len(src),updates=n_map+n_lib,
            task_updates=t*(n_map+n_lib),map_updates=n_map,library_updates=n_lib,
            observations=(n_map+2*n_lib)*t*100,seconds=sum(v["elapsed"] for v in src))
    group("episodes_transfer",rows("episodes","transfer-*.json.gz",96),4,200)
    for mode in ("trained","fixed"):
        group("episode-val_"+mode,rows("episode-val",mode+"-*.json.gz",250),4,200)
    group("locality",(r for item in rows("locality","locality-*.json.gz",96)
                      for r in item["runs"].values()),4,200)
    group("address_val",(r for entry in rows("address-val","heads-*.json.gz",50)
                         for r in entry["runs"].values() if r["mode"]!="fixed" or r["hl"]),4,200)
    group("rate_val",rows("rate-val","rate-*.json.gz",240),4,200)
    group("rate_target",rows("rate-target","target-*.json.gz",60),4,200)
    group("signal_val",rows("signal-val","signal-*.json.gz",200),4,200)
    group("residual_val",rows("residual-val","res-*.json.gz",250),4,200)
    total = {k:sum(v[k] for v in result.values()) for k in ("runs","updates","task_updates","seconds")}
    assert total["updates"] == 358000+33600+55488+2000+33600+145360+19200+48000+57600+70000+12000+40000+50000
    search = [r for entry in rows("polish","search-*.json.gz",120) for r in entry["runs"].values()]
    separate = {k:sum(item[k] for item in search) for k in
                ("trials","accepted","gradients","elapsed","gradient_time")}
    assert separate["trials"]==184320 and separate["gradients"]==1920
    changes, = rows("route-order","scores.json.gz",1)
    ordered = dict(gradients=len(changes["raw"]),
                   modifications=sum(len(r["results"]) for r in changes["raw"]),
                   elapsed=changes["elapsed"],ranking_seconds=changes["ranking_seconds"])
    assert (ordered["gradients"],ordered["modifications"])==(120,1440)
    return dict(groups=result,total=total,discrete_search=separate,simultaneous_changes=ordered)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args = p.parse_args()
    print(json.dumps(extra(args.root),indent=2))
