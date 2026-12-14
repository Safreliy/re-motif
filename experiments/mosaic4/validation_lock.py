"""Verify source budgets, artifacts, validation wiring and paired starts before test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from audit import require
from audit_source import summarize_source
from stats import records,PRIMARY
from validation_rank import rank


def lock(folder):
    table = {}
    for tag in "bcdfgh":
        source = folder/f"{tag}01.jsonl"
        fits = list(records([source]))
        pop = 64 if tag=="c" else 16
        steps = 1500 if tag=="d" else 300
        mode = dict(f="spatial",g="mesh",h="dag").get(tag,"free")
        for fit in fits:
            require(fit["config"].get("mode","free")==mode and fit["config"]["pack"]==8, "Source mode")
        audit = summarize_source(fits,None,steps,pop)
        table[tag+"01"] = dict(mode=mode,steps=steps,population=pop,
            sha256=sha256(source.read_bytes()).hexdigest(),totals=audit["totals"],
            artifacts={r["checkpoint"]:dict(seed=r["seed"],grow=r["config"]["grow"],sha256=r["sha256"])
                       for r in fits})
    files = [folder/f"{tag}02.jsonl" for tag in "bcdefgh"]
    for file in files:
        tag = file.stem[0]
        src = table["b01" if tag=="e" else tag+"01"]
        for row in records([file]):
            if row["method"] not in PRIMARY or row["k"]!=100:
                continue
            fit = src["artifacts"][row["source"]]
            require(row["seed"]==fit["seed"] and fit["grow"]==(row["method"]==PRIMARY[0]), "Crossed arms")
            require(row.get("mode","free")==src["mode"], "Wrong adaptation mode")
            require(row["adapt"]==({"reg":.01} if tag=="e" else {}), "Adaptation settings")
    result = rank(files)
    require(result["winner"]==5,"Unexpected winner")
    return result,table


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--rank",type=Path)
    args = parser.parse_args()
    ranked,source = lock(args.folder)
    if args.rank:
        require(json.loads(args.rank.read_text())==ranked,"Ranking mismatch")
    print(json.dumps(source,indent=2))
