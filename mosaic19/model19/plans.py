"""Construct dev-only comparison plans using the chosen bank size."""
import argparse
import json
from pathlib import Path


def model_plan(k, mode):
    q = {192:80,176:131}[k]
    paths = {i:f"runs/bank/L{i:02}_K{k:03}_S2_R0_all_q4x{q}.pt" for i in range(40)}
    if mode=="dp":
        return {"dp6":{i:{"dp":6} for i in paths},
                "b7":{i:f"runs/bank/L{i:02}_B7.pt" for i in paths},
                "bank40":paths}
    if mode=="full":
        return {"bank40":paths, "mixed40":{i:{"bits":2,"upgrade":138} for i in paths}}
    if mode=="depth":
        return {f"bank{n}":dict(list(paths.items())[:n]) for n in (1,5,10,20,40)}
    if mode=="prefix":
        original = {i:paths[i] for i in (0,3,20)}
        plans = {"first_two":{i:paths[i] for i in (0,3)}, "first_three":original}
        for name in ("refit","extra"):
            plans[name] = {**original,20:paths[20].replace("_all_",f"_{name}_")}
        return plans
    raise ValueError(mode)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k",type=int,choices=(192,176))
    parser.add_argument("mode",choices=("full","depth","prefix","dp"))
    args = parser.parse_args()
    plan = model_plan(args.k,args.mode)
    out = Path("runs")/f"{args.mode}{args.k}.json"
    out.write_text(json.dumps(plan,indent=2),encoding="utf-8")
    print(out)
