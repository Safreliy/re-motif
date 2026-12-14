"""Count distinct candidate edits among trials evaluated against the same parent."""
import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path


def audit(folder):
    totals={}
    groups=[]
    for kind in ("static","frequency","local_static","local_frequency"):
        counts=Counter()
        for seed in range(5):
            path=folder/f"s_{kind}_{seed}.json"
            source=json.loads(path.read_bytes())
            for record in source["lineage"]:
                stages=sorted({r["stage"] for r in record["trials"]})
                assert len(stages)==3
                for stage in stages:
                    rows=[r for r in record["trials"] if r["stage"]==stage]
                    assert len(rows)==4 and len({r["previous"]["ce"] for r in rows})==1
                    by_key={}
                    by_value={}
                    for r in rows:
                        # growth.py: j % 4 >= 2 selects the half mask, whose parity
                        # depends only on the stage. All trials here start at its
                        # same parent map. start and defs identify target ports.
                        key=(r["from_port"],r["start"],r["index"]%4>=2,
                             json.dumps(r["defs"],separators=(",",":")))
                        out=(r["ce"],r["acc"],r["replacements"])
                        by_key.setdefault(key,[]).append(r["index"])
                        by_value.setdefault(out,[]).append(r["index"])
                        gain=r["previous"]["ce"]-r["ce"]-record["price"]*r["bits"]
                        assert abs(gain-r["gain"])<1e-12
                    assert list(by_key.values())==list(by_value.values())
                    best=max(rows,key=lambda r:r["gain"])
                    winner=best["index"] if best["gain"]>0 else None
                    assert all(r["accepted"]==(r["index"]==winner) for r in rows)
                    counts.update(scored=len(rows),distinct=len(by_key),accepted=int(winner is not None),
                                  positive=sum(r["gain"]>0 for r in rows))
                    groups.append(dict(bank=source["id"],generation=record["generation"],
                                       stage=stage,classes=list(by_key.values()),accepted=winner))
        totals[kind]=dict(counts)
    return dict(totals=totals,groups=groups)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=audit(args.folder)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["totals"])
