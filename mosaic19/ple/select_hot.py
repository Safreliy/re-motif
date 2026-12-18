"""Predeclared #5301. Compare complete dev runs with a separate WDDM table."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys


def read(root,number):
    job, = [j for j in map(json.loads,(root/"jobs.jsonl").read_bytes().splitlines())
            if j["job"]==str(number) and j["code"]==0]
    tag = job["args"][job["args"].index("--tag")+1]
    path = root/f"infer_{tag}.jsonl"
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    pid, = {r["pid"] for r in events}
    print(number,job["pid"],pid,path.name,hashlib.sha256(path.read_bytes()).hexdigest())
    def rows(name):
        return [r for r in events if r["event"]==name]
    start, = rows("start")
    args = start["args"]
    assert args["tag"]==tag and args["hot"]==(number==328)
    assert args["ordered_bank"] and args["bank"]=="K176_S2_R0_all_q4x131"
    assert args["compact_ple"] and args["ple"]==1 and args["ple_head"] is None
    assert not args["cpu_layers"] and args["cap"]==0 and args["dense"]==4
    assert args["chunk"]==256 and args["sliced_attn"] and args["depth"]==40
    assert args["contexts"]==[64,2048,8192] and args["repeats"]==3 and args["decode"]==8
    assert [r["layer"] for r in rows("layer")]==list(range(40))
    banks = {r["layer"]:r["sha256"] for r in rows("bank")}
    assert sorted(banks)==list(range(40))
    loaded, = rows("loaded")
    ple, = rows("ple")
    table = 160003584*16+160003584//2+160003584//256*4
    if args["hot"]:
        table += 223170*(128+4)+2
    assert ple["registered_cuda"]==table
    assert loaded["registered_cpu"]==loaded["ple_cpu_bytes"]==0
    assert loaded["experts_bytes"]==10725867520
    assert loaded["registered_bytes"]==loaded["registered_cuda"]==table+10725867520+1500351256
    trace = {313:"ops_nvml_303_3340.csv",328:"ops_nvml_328_28120.csv"}[number]
    with (root/trace).open(encoding="utf-8-sig") as f:
        samples = [(float(r["unix_s"]),int(r["free_B"])) for r in csv.DictReader(f)
                   if r["job"]==str(number)]
    previous = {r["context"]:r["utc_ns"]/1e9 for r in rows("warmup")}
    telemetry = []
    assert [(r["context"],r["rep"]) for r in rows("bench")]==[
        (c,i) for c in args["contexts"] for i in range(3)]
    for r in rows("bench"):
        cache = r["cache_storage"]
        assert r["cache_tokens"]==r["context"]+8 and len(r["generated"])==9
        assert set(cache)=={"cuda:0"} and cache["cuda:0"]>0
        end = r["utc_ns"]/1e9
        within = [free for ts,free in samples if previous[r["context"]]<ts<=end]
        previous[r["context"]] = end
        telemetry.append([number,pid,table,loaded["registered_cuda"],r["context"],r["rep"],
                          cache["cuda:0"],r["total"]-r["physical_used_end"],
                          loaded["wddm"]["shared"],r["wddm"]["shared"]-loaded["wddm"]["shared"],
                          r["wddm"]["dedicated"],r["peak_allocated"],r["peak_reserved"],
                          r["prefill"],r["decode_ms"],len(within),min(within)])
    dev = {r["id"]:r for r in rows("dev")}
    assert len(dev)==len(rows("dev"))==21
    totals = {r["corpus"]:r["ppl"] for r in rows("total")}
    assert set(totals)=={"pilot","prose"}
    for domain,n in [("pilot",17),("prose",4)]:
        docs = [r for r in dev.values() if r["corpus"]==domain]
        assert len(docs)==n and all(r["targets"]==255 for r in docs)
        assert math.isclose(totals[domain],math.exp(math.fsum(r["nll"] for r in docs)/(255*n)))
    prompt, = rows("prompt")
    sql, = rows("sql")
    signature = ({k:v for k,v in args.items() if k not in ("tag","hot")},banks,prompt["sha256"],
                 {k:(r["corpus"],r["token_sha256"],r["targets"]) for k,r in dev.items()},
                 {r["id"]:(r["token_sha256"],r["gold"]) for r in sql["rows"]})
    print("PLE",table,"all",loaded["registered_cuda"],"SQL",sql["correct"],"PPL",totals)
    return signature,dev,telemetry


def main(root,anchor):
    sig,a,t = read(root,313)
    sig2,b,u = read(root,328)
    assert sig==sig2
    teacher = json.loads(anchor.read_bytes())
    summary = []
    for name,base in [("pilot",teacher),("prose",teacher["prose"])]:
        groups = {}
        for r in base["rows"]:
            assert a[r["id"]]["corpus"]==name
            groups.setdefault(r["domain"],[]).append(r["id"])
        strata = [sorted(groups[k]) for k in sorted(groups)]
        def score(ids):
            return [math.fsum(run[i]["nll"] for i in ids)/(255*len(ids)) for run in (a,b)]
        def change(ids):
            x,y = score(ids)
            return 100*math.expm1(y-x)
        rng = random.Random(1919)
        boot = sorted(change([rng.choice(g) for g in strata for _ in g]) for _ in range(5000))
        ids = [i for g in strata for i in g]
        row = [name,len(ids),*map(math.exp,score(ids)),change(ids),boot[125],boot[4874],
               sum(b[i]["nll"]<a[i]["nll"] for i in ids)]
        summary.append(row)
        print(row)
    print("selected","compact+hot" if all(r[4]<0 for r in summary) else "compact")
    with Path("hot_pair.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["domain","docs","ppl_313","ppl_328","delta_pct","lo95","hi95","wins"])
        w.writerows(summary)
    with Path("hot_memory.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["job","pid","ple","registered_cuda","context","rep","cache_cuda","free_end",
                    "shared_loaded","delta_shared","dedicated","peak_allocated","peak_reserved",
                    "prefill_s","decode_ms","nvml_samples","nvml_min_free"])
        w.writerows(t+u)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
