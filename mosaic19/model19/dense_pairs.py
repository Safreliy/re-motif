"""Match the K176 streaming factorial to job 276 and report paired NLL contrasts."""
import csv
import itertools
import json
import math
from pathlib import Path
import random
import sys


def packed_rows(path,sha,rows):
    events = list(map(json.loads,path.read_bytes().splitlines()))
    events = [e for e in events if e["pid"]==31500]
    start, = [e for e in events if e["event"]=="start"]
    a = start["args"]
    assert a["ple"]==a["cap"]==0 and a["dense"]==4 and a["sliced_attn"] and not a["ordered_bank"]
    assert [e["layer"] for e in events if e["event"]=="bank"]==list(range(40))
    assert {e["path"].replace(chr(92),"/"):e["sha256"] for e in events if e["event"]=="bank"}==sha
    dev = [e for e in events if e["event"]=="dev"]
    assert len(dev)==len(rows)==21
    for e,r in zip(dev,rows,strict=True):
        assert (e["id"],e["token_sha256"],e["targets"])==(r["id"],r["token_sha256"],255)
    return dev


def contrasts(group,rows):
    n = len(rows)
    rng = random.Random(1919)
    strata = [[i for i,r in enumerate(rows) if r["domain"]==d] for d in sorted({r["domain"] for r in rows})]
    draws = (list(itertools.product(range(4),repeat=4)) if n==4 else
             [[rng.choice(s) for s in strata for _ in s] for _ in range(5000)])
    means = {}
    for k in ("bank40","io","internal","dense4","packed276"):
        assert all(r["metrics"][k]["targets"]==255 for r in rows)
        means[k] = [r["metrics"][k]["nll"]/255 for r in rows]
    def avg(v):
        return math.fsum(v)/len(v)
    for a,b in (("bank40","io"),("bank40","internal"),("bank40","dense4"),
                ("io","dense4"),("internal","dense4"),("dense4","packed276")):
        delta = [y-x for x,y in zip(means[a],means[b],strict=True)]
        samples = sorted(avg([delta[i] for i in ids]) for ids in draws)
        yield dict(group=group,A=a,B=b,targets=255*n,ppl_a=math.exp(avg(means[a])),
                   ppl_b=math.exp(avg(means[b])),delta_nll_per_token=avg(delta),
                   growth=100*math.expm1(avg(delta)),wins_B=sum(v<0 for v in delta),
                   lo=100*math.expm1(samples[math.ceil(.025*len(samples))-1]),
                   hi=100*math.expm1(samples[math.ceil(.975*len(samples))-1]))


if __name__=="__main__":
    d = json.loads(Path(sys.argv[1]).read_bytes())
    rows = d["rows"]+d["prose"]["rows"]
    for r,e in zip(rows,packed_rows(Path(sys.argv[2]),d["sha256"],rows),strict=True):
        r["metrics"]["packed276"] = e
    pairs = list(contrasts("tech",rows[:17]))+list(contrasts("prose",rows[17:]))
    out = csv.DictWriter(sys.stdout,fieldnames=list(pairs[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(pairs)
