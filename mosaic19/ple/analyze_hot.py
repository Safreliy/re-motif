"""Paired compact PLE diagnostics. No test data."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys


def summarize(path,anchor):
    data = json.loads(path.read_bytes())
    print(path.name,hashlib.sha256(path.read_bytes()).hexdigest(),data["pid"])
    for key in ("train_sha256","ids_sha256","rows_sha256","build","buffers"):
        print(key,data[key])
    assert sum(data["buffers"].values())==2672017634
    assert data["buffers"]["hot_ids"]==223170*4 and data["buffers"]["hot_bytes"]==223170*128
    all_rows = data["docs"]
    assert len({r["doc"] for r in all_rows})==len(all_rows)==29
    manifest = json.loads((anchor.parent/"pilot.json").read_bytes())
    assert manifest["files"]["train"]==dict(n=82,sha256=data["train_sha256"])
    old = json.loads((path.parent/"ple_compact.json").read_bytes())
    assert len(old["docs"])==17 and old["bytes"]==2642559192
    overlap = {r["doc"]:r for r in all_rows if r["group"]=="technical" and r["split"]=="dev"}
    assert len(overlap)==17 and len({r["doc"] for r in old["docs"]})==17
    for r in old["docs"]:
        assert r["compact"]==overlap[r["doc"]]["compact"]
        assert r["tokens"]==overlap[r["doc"]]["tokens"]
    assert all(r["tokens"]==256 for r in all_rows)
    assert {r["doc"] for r in all_rows if r["split"]=="calibration"}=={
        start+i for start in (200000,250000) for i in range(4)}
    base = json.loads(anchor.read_bytes())
    for split in ("calibration","dev"):
        selected = [r for r in all_rows if r["split"]==split]
        if split=="calibration":
            delta = mean(r["hot"]["out"]-r["compact"]["out"] for r in selected)
            assert math.isclose(data["calibration_delta"],delta)
            print("calibration delta",delta)
        for group in ("technical","prose"):
            rows = sorted((r for r in selected if r["group"]==group),key=lambda r:r["doc"])
            assert len(rows)==(17 if split=="dev" and group=="technical" else 4)
            assert all(r["tokens"]*16==r["rows"] and 0<=r["hits"]<=r["rows"] for r in rows)
            if split=="dev":
                corpus = base if group=="technical" else base["prose"]
                domain = {r["id"]:r["domain"] for r in corpus["rows"]}
                strata = [[r for r in rows if domain[r["doc"]]==key] for key in sorted(set(domain.values()))]
            else:
                strata = [rows]
            rng = random.Random(1919)
            boot = sorted(mean(r["hot"]["out"]-r["compact"]["out"] for r in
                               (rng.choice(g) for g in strata for _ in g)) for _ in range(5000))
            values = [mean(r[mode]["out"] for r in rows) for mode in ("compact","hot")]
            hits = sum(r["hits"] for r in rows)
            n = sum(r["rows"] for r in rows)
            temp = [max(r["temp_"+mode]["temporary"] for r in rows) for mode in ("compact","hot")]
            yield [split,group,len(rows),hits,n,hits/n,*values,values[1]-values[0],
                   boot[125],boot[4874],*temp]


if __name__=="__main__":
    rows = list(summarize(Path(sys.argv[1]),Path(sys.argv[2])))
    with Path("compact_hot.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["split","group","docs","hits","rows","coverage","compact_rel","hot_rel",
                    "delta","lo95","hi95","compact_temp_max","hot_temp_max"])
        w.writerows(rows)
