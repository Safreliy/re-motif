"""Count completed research updates from per-run records. No GPU or test data needed."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def ledger(root):
    entries = defaultdict(lambda:defaultdict(lambda:dict(runs=0,updates=0,task_updates=0,seconds=0.)))
    def add(series,phase,row):
        info = entries[series][phase]
        info["runs"] += 1
        info["updates"] += row["steps"]
        info["task_updates"] += row["steps"]*len(row.get("correct",row.get("tasks",[])))
        info["seconds"] += row["elapsed"]
        assert len(row.get("correct",row.get("tasks",[]))) in (4,8,12)
        assert row["steps"]==(1000 if phase=="source" else 200)
    def read(folder,pattern,n):
        files = sorted((root/folder).glob(pattern))
        if len(files)!=n:
            raise ValueError(f"{folder}/{pattern}: {len(files)} vs {n}")
        for f in files:
            yield json.loads(gzip.decompress(f.read_bytes()) if f.suffix==".gz" else f.read_bytes())
    for d in read("probe","base-*.json",12):
        add("dynamics","source",d["source"])
        add("dynamics","adapt",d["adapt"])
    for d in read("probe","rotate-*.json",16):
        add("rotation","source",d["source"])
        for pair in d["pairs"]:
            for k in ("original","rotated"):
                add("rotation","adapt",pair[k])
    for folder,series in (("depth","levels_source"),("depth-confirm","levels_frozen"),
                          ("depth-extra","levels_after_freeze")):
        for d in read(folder,"depth-*.json" if folder=="depth" else "cpu-*.json.gz",30):
            if folder!="depth-extra":
                add(series,"source",d["source"])
            for r in d["transfer"]:
                add(series,"adapt",r)
    for d in read("depth-folds","fold-*.json",24):
        for r in d["source"].values():
            add("nested_folds","source",r)
        for runs in d["transfer"].values():
            for r in runs:
                add("nested_folds","adapt",r)
    totals = {k:sum(s[k] for series in entries.values() for s in series.values())
              for k in ("runs","updates","task_updates","seconds")}
    assert totals["updates"]==358000
    return dict(series=entries,total=totals)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(ledger(parser.parse_args().root),indent=2))
