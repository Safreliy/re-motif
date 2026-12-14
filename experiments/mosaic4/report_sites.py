"""Exact addresses for every accepted macro in source and two transfer budgets.

Counts cover direct and nested sites before spatial replication. Source placements
are reconstructed from the proposal log. Transfer placements come from NM4.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from zipfile import ZipFile

import export
import graph_lineage


def walk(lib,g):
    records=[]
    def visit(graph,levels,prefix):
        state=list(levels)
        for index,(kind,src) in enumerate(graph["nodes"]):
            d=[state[i] for i in src]
            path=prefix+[str(index)]
            sub=lib[kind]
            start=max(d)+1
            if "nodes" in sub:
                records.append((kind,start,".".join(path)))
                state.extend(visit(sub,d,path))
            else:
                state.extend([start]*len(sub["addr"]))
        return [state[i] for i in graph["out"]]
    visit(g,[0]*g["n"],[])
    return records


def build(source,archive,lineage):
    expected=json.loads(lineage.read_text())
    libs={}
    rows={}
    observed=Counter()
    seen=set()
    def place(family,seed,split,task,rep,graph):
        context=family,seed,split,task,rep
        assert context not in seen
        seen.add(context)
        lib=libs[family,seed]
        for idx,level,path in walk(lib,graph):
            key=f"{family}/{seed}/{idx}"
            rows[key].setdefault(split,[]).append([task,rep,level,path])
            direction="nested" if "." in path else "direct"
            for axis in ("usage",direction):
                observed[key,axis,split,task,level]+=1
    for name in ("f01","h01"):
        for line in (source/(name+".jsonl")).open():
            item=json.loads(line)
            if not item["config"]["grow"]:
                continue
            family,seed=item["config"]["mode"],item["seed"]
            lib,types,graphs=graph_lineage.rebuild(item)
            libs[family,seed]=lib
            for idx in types:
                rows[f"{family}/{seed}/{idx}"]={}
            for phase,task,graph in graphs:
                place(family,seed,"source",f"c{task:02}",phase,graph)
    with ZipFile(archive/"models.zip") as z:
        def load(record,kind):
            data=z.read("models/"+record["paths"][kind])
            assert sha256(data).hexdigest()==record[kind+"_sha"]
            return data
        for line in (archive/"replay.jsonl").open():
            record=json.loads(line)
            method=record["method"]
            if method not in ("free_grow","dag_grow") or record["k"] not in (20,100):
                continue
            family="dag" if method=="dag_grow" else "spatial"
            seed=record["seed"]
            model=export.decode(load(record,"shared"),load(record,"task"))
            assert model["lib"]==libs[family,seed]
            place(family,seed,"k"+str(record["k"]),record["task"],record["support"],model["map"])
    counts=Counter()
    for family,items in expected.items():
        for row in items:
            key=f'{family}/{row["seed"]}/{row["id"]}'
            for axis in ("usage","direct","nested"):
                for split,tasks in row.get(axis,{}).items():
                    for task,levels in tasks.items():
                        for level,n in levels.items():
                            counts[key,axis,split,task,int(level)]+=n
    assert counts==observed and len(rows)==80 and len(seen)==740
    print(len(rows),"types",len(seen),"graphs",sum(counts.values())//2,"macro calls")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    base=Path("docs/mosaic4")
    p.add_argument("--source",type=Path,default=base/"raw")
    p.add_argument("--archive",type=Path,default=base/"report-test")
    p.add_argument("--lineage",type=Path,default=base/"graph_lineage.json")
    p.add_argument("--out",type=Path,default=base/"report-sites.json")
    a=p.parse_args()
    a.out.write_text(json.dumps(build(a.source,a.archive,a.lineage),sort_keys=True,separators=(",",":"))+"\n")

