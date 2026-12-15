"""Paired exploratory contrasts on the matched 132-query train subsets."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_cycle import SEEDS, METRICS, sha, require, load, bootstrap, interval
else:
    from audit_cycle import SEEDS, METRICS, sha, require, load, bootstrap, interval


TRAIN = ["pg_en","pg_ru","fiqa_en"]
METHODS = ["both_contrast","random_gain_contrast","both_contiguous","random_gain_contiguous"]


def audit(root,labels):
    swap = root/"swap"
    meta = json.loads((swap/"swap.json").read_text("utf8"))
    require(meta["split"]=="dev" and meta["index"]=="fixed" and meta["args"]["batch"]==64,
            "wrong experiment")
    expected = {}
    train = {}
    pair_hash = {}
    for key in TRAIN:
        folder = root/key
        pairs = folder/"pairs.jsonl"
        train[key] = [json.loads(line)["id"] for line in pairs.read_text("utf8").splitlines()]
        require(len(set(train[key]))==len(train[key])==132,"wrong training count")
        pair_hash[key] = sha(pairs)
        for method in METHODS:
            for s in SEEDS:
                file = folder/f"{method}.{s}.pt"
                expected[f"lang/{key}/{file.name}"] = sha(file)
    require({x[:-2]+"en" for x in train["pg_ru"]}==set(train["pg_en"]),"translations")
    tables = {}
    groups = {}
    ids = {}
    for key in TRAIN:
        domain,lang = key.split("_")
        ids[key],groups[key],scores = load(swap,labels[domain],domain,meta,expected,lang)
        require(not set(ids[key]).intersection(train[key]),"training IDs in dev")
        tables[key] = {"base":scores["base"]}
        for method in METHODS:
            tables[key][method] = np.stack([
                np.mean([scores[f"lang/{source}/{method}.{s}.pt"] for s in SEEDS],axis=0)
                for source in TRAIN],axis=1)
    require(groups["pg_ru"]==groups["pg_en"] and
            [x[:-2]+"en" for x in ids["pg_ru"]]==ids["pg_en"],"unaligned evaluation pairs")
    report = dict(split="dev",exploratory=True,swap_sha256=sha(swap/"swap.json"),
                  seeds=SEEDS,metrics=METRICS,train_order=TRAIN,train_pairs_sha256=pair_hash,
                  bootstrap=dict(seed=808,n=10000,units=["pg_family","fiqa_query"]),
                  means={k:{m:v.mean(0).tolist() for m,v in t.items()} for k,t in tables.items()})
    rng = np.random.default_rng(808)
    data = {}
    for k in TRAIN:
        # Each row has [method, train source, metric]. The last two methods
        # directly subtract the random control, before resampling.
        t = tables[k]
        rows = [t[m] for m in METHODS]
        data[k] = np.stack(rows+[rows[0]-rows[1],rows[2]-rows[3]],axis=1)
    pg = np.stack([data["pg_en"],data["pg_ru"]],axis=1)
    fiqa = data["fiqa_en"]
    # Bootstrap once per domain, preserving correlations between controls.
    reps_pg = bootstrap(pg,groups["pg_en"],rng,10000)
    reps_fiqa = bootstrap(fiqa,groups["fiqa_en"],rng,10000)

    def contrasts(p,f):
        domain_pg = p[:,0,:,0]-p[:,0,:,2]
        domain_fiqa = f[:,:,0]-f[:,:,2]
        language_en = p[:,0,:,0]-p[:,0,:,1]
        language_ru = p[:,1,:,0]-p[:,1,:,1]
        return dict(pg_en_train_minus_fiqa_en_on_pg_en=domain_pg,
                    pg_en_train_minus_fiqa_en_on_fiqa_en=domain_fiqa,
                    domain_interaction_en=domain_pg-domain_fiqa,
                    pg_en_train_minus_pg_ru_on_pg_en=language_en,
                    pg_en_train_minus_pg_ru_on_pg_ru=language_ru,
                    language_interaction_pg=language_en-language_ru)
    avg = contrasts(pg.mean(0,keepdims=True),fiqa.mean(0,keepdims=True))
    draws = contrasts(reps_pg,reps_fiqa)
    names = METHODS+["both_minus_random_contrast","both_minus_random_contiguous"]
    report["contrasts"] = {key:{name:interval(avg[key][0,i],samples[:,i])
                                for i,name in enumerate(names)} for key,samples in draws.items()}
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lang",type=Path)
    for key in ("pg","fiqa","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args = p.parse_args()
    result = audit(args.lang,dict(pg=args.pg,fiqa=args.fiqa))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for key,rows in result["contrasts"].items():
        print(key,rows["both_contrast"]["ndcg10"])
