"""Summarize a diagnose.py report without torch or a checkpoint."""
import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median


def geometry(routes):
    """Count unordered pairs of slots referencing the same block, including collisions."""
    slots = [(i,j,b) for i,row in enumerate(routes) for j,b in enumerate(row)]
    pairs = [ii-i for (i,_,b),(ii,_,bb) in itertools.combinations(slots,2) if b == bb]
    return dict(pairs=len(pairs), same_layer=pairs.count(0),
                distance=mean(pairs) if pairs else None,
                histogram={str(k): v for k,v in sorted(Counter(pairs).items())},
                distinct_rows=len({tuple(sorted(r)) for r in routes}))


def check(condition, what):
    if not condition:
        raise ValueError(what)


def summarize(report):
    routes = report["graph"]["routes"]
    counts = report["counts"]
    k = len(counts)
    check(routes == report["trace"], "unexpected A/B trace")
    check(Counter(itertools.chain.from_iterable(routes)) ==
          Counter(dict(enumerate(counts))), "inconsistent calls")
    geom = geometry(routes)
    total = sum(counts)
    probs = [n/total for n in counts if n]
    effective = math.exp(-sum(p*math.log(p) for p in probs))
    check(math.isclose(effective, report["effective_blocks"],rel_tol=2e-6), "entropy")
    cos = report["output_cos"]
    out_pairs = [cos[i][j] for i,j in itertools.combinations(range(k),2)]
    grad = []
    by_distance = {}
    check(len(report["conflict"])==k, "missing block gradients")
    for b,c in enumerate(report["conflict"]):
        slots = [[i,j] for i,row in enumerate(routes) for j,val in enumerate(row) if val==b]
        check(c["block"]==b and c["slots"]==slots, "slot indices")
        pairs = list(itertools.combinations(slots,2))
        check(len(c["pair_cos"])==len(pairs), "slot gradient length")
        for ((i,_),(ii,_)),sim in zip(pairs,c["pair_cos"]):
            by_distance.setdefault(str(ii-i),[]).append(sim)
            grad.append(sim)
    check(geom["pairs"]==len(grad), "pair count")
    effects = {}
    n = report["tokens"]
    check(math.isclose(math.exp(report["nll_sum"]/n),report["ppl"],rel_tol=1e-6), "ppl")
    for item in report["interventions"]:
        logratio = (item["nll_sum"]-report["nll_sum"])/n
        check(math.isclose(math.exp(logratio),item["ppl_ratio"],rel_tol=1e-6), "ablation ratio")
        group = effects.setdefault(item["kind"],[])
        check(item["index"] == len(group) if item["index"] is not None else not group,
              "ablation index")
        group.append(100*math.expm1(logratio))
    block, layer = effects["disable_block"], effects["disable_ffn"]
    check(len(block)==k and len(layer)==len(routes), "missing ablations")
    check(abs(effects["restored"][0])<1e-3, "failed to restore original graph")
    return dict(kind=report["graph"]["kind"], seed=report["config"]["seed"],
                step=report["step"], dev_tokens=n, dev_prefix_ppl=report["ppl"],
                geometry=geom, unused=k-len(probs), max_fraction=max(probs),
                effective=effective, output_cos_median=median(out_pairs) if out_pairs else None,
                output_cos_max=max(out_pairs,default=None),
                gradient_sum_error=report["gradient_sum_error"],
                conflict_pairs=sum(v<0 for v in grad),
                grad_cos_median=median(grad) if grad else None,
                grad_cos_by_distance={d:dict(n=len(g),median=median(g),negative=sum(v<0 for v in g))
                                      for d,g in sorted(by_distance.items())},
                most_sensitive_block=block.index(max(block)),
                most_sensitive_layer=layer.index(max(layer)),
                ppl_change_pct=effects)


def match_nearby(base, nearby):
    """Match gradient pairs by original FFN identities, even after reordering."""
    for key in ("tokens","step","data_sha256","dev_docs","budget","bf16"):
        check(base[key]==nearby[key],key)
    check(base["config"]["seed"]==nearby["config"]["seed"],"seed")
    rows=base["trace"]
    order=list(range(0,len(rows),2))+list(range(1,len(rows),2))
    check([rows[i] for i in order]==nearby["trace"],"unexpected permutation")

    def keyed(report, index):
        result={}
        for block in report["conflict"]:
            for ((i,_),(j,_)),cos in zip(itertools.combinations(block["slots"],2),
                                          block["pair_cos"], strict=True):
                key=(block["block"],*sorted((index[i],index[j])))
                check(i!=j and key not in result,"duplicate position in row")
                result[key]=(j-i,cos)
        return result

    old=keyed(base,range(len(rows)))
    new=keyed(nearby,order)
    check(old.keys()==new.keys(),"gradient pair mismatch")
    buckets={"closer":[],"unchanged":[],"farther":[]}
    for key,(distance,cos) in old.items():
        d,c=new[key]
        name="closer" if d<distance else "farther" if d>distance else "unchanged"
        buckets[name].append(c-cos)
    return {name:dict(n=len(vals),higher=sum(v>0 for v in vals),
                      median_change=median(vals) if vals else None)
            for name,vals in buckets.items()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",nargs="+",type=Path)
    parser.add_argument("--match-nearby",action="store_true",
                        help="compare two diagnostics in order: shared, nearby")
    args=parser.parse_args()
    reports=[]
    for path in args.reports:
        report=json.loads(path.read_text(encoding="utf-8-sig"))
        print(json.dumps(dict(path=str(path),**summarize(report)),allow_nan=False))
        if args.match_nearby:
            reports.append(report)
    if args.match_nearby:
        check(len(reports)==2,"expected shared, nearby")
        print(json.dumps(match_nearby(*reports),allow_nan=False))
