"""Cross-check resident PLE payload and observed end-of-step memory in full text runs."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def audit(path):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    pid, = {r["pid"] for r in data}
    def group(event):
        return [r for r in data if r["event"]==event]
    start, = group("start")
    args = start["args"]
    assert args["depth"]==40 and not args["cpu_layers"]
    assert [r["layer"] for r in group("layer")]==list(range(40))
    assert len(group("dev"))==21 and len(group("total"))==2 and len(group("sql"))==1
    assert args["ple"]==1 and args["ple_head"] is None
    compact = args.get("compact_ple",False)
    if compact:
        assert args["ordered_bank"] and args["dense"]==4 and args["cap"]==0
        assert len(group("bank"))==40
    table, = group("ple")
    loaded, = group("loaded")
    assert loaded["ple_cpu_bytes"]==loaded["registered_cpu"]==0
    ple = table["registered_cuda"]
    expected = 160003584*18
    if compact:
        expected = 160003584*16 + 160003584//2 + 160003584//256*4
    if args["hot"]:
        expected += 223170*132+2
    assert ple==expected
    total = loaded["registered_cuda"]
    experts = loaded["experts_bytes"]
    other = total-ple-experts
    assert total==loaded["registered_bytes"] and other==1500351256
    for context in args["contexts"]:
        runs = [r for r in group("bench") if r["context"]==context]
        assert [r["rep"] for r in runs]==list(range(args["repeats"]))
        assert all(r["cache_tokens"]==context+args["decode"] and set(r["cache_storage"])=={"cuda:0"}
                   for r in runs)
        headroom = min(r["total"]-r["physical_used_end"] for r in runs)
        shared = max(r["wddm"]["shared"] for r in runs)
        yield [path.name,hashlib.sha256(path.read_bytes()).hexdigest(),pid,context,total,
               experts,ple,other,headroom,shared,shared-loaded["wddm"]["shared"]]


if __name__=="__main__":
    root = Path(sys.argv[1])
    rows = [row for tag in ("q214","chosenple1","ordered176compact",*sys.argv[2:]) for row in audit(root/f"infer_{tag}.jsonl")]
    with Path("full.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["source","sha256","pid","context","registered_cuda","experts","ple","other",
                    "min_free_end","max_shared_end","shared_delta_vs_loaded"])
        w.writerows(rows)
