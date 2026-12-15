"""Development-only matched-size language test, separate from model selection."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .__main__ import main, parse, select_train
from .pairs import read
from .swap import run


def experiment(args):
    base = Path(args.out)
    settings = dict(train_split="train2",domain="pg",sources="manual,dba")
    rows,_ = select_train(Path(args.data)/"pg",SimpleNamespace(**settings))
    by_id = {r["id"]:r for r in rows}
    ru = [q for q in rows if q["lang"]=="ru"]
    for q in ru:
        peer = by_id[q["id"][:-2]+"en"]
        if peer["pos"]!=q["pos"] or peer["lang"]!="en":
            raise ValueError("translation mismatch")
    if len(ru)*2!=len(rows):
        raise ValueError("need complete language pairs")
    n = len(ru)
    common = ["--cache",args.cache,"--data",args.data,"--model",args.model,"--device",args.device,
              "--seeds","81,82,83","--depth","4","--batch","32","--steps","36","--width","32",
              "--changes","1","--lr",".25","--kd","1","--anchor","6","--limit",str(n),
              "--methods","both,random_gain","--groups","contiguous,"+args.contrast]
    paths = []
    for domain,language in [("pg","en"),("pg","ru"),("fiqa","en")]:
        folder = base/(domain+"_"+language)
        cmd = common + ["--domain",domain,"--out",str(folder),"--language",language]
        if domain=="pg":
            cmd.extend(["--train_split","train2","--sources","manual,dba"])
        main(parse(cmd))
        if len(read(folder/"pairs.jsonl"))!=n:
            raise ValueError("unmatched sample count")
        for method in ("both","random_gain"):
            for group in ("contiguous","contrast"):
                for seed in (81,82,83):
                    paths.append(str(folder/f"{method}_{group}.{seed}.pt"))
    run(SimpleNamespace(model=args.model,cache=args.cache,data=args.data,device=args.device,
                        out=str(base/"swap"),maps=paths,compact=None,plan=None,labeled=False,
                        split="dev",batch=64,repeats=0))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="lang")
    p.add_argument("--contrast",default="ce/groups/contrast.pt")
    p.add_argument("--device",default="cuda")
    p.add_argument("--data",default="data")
    p.add_argument("--cache",default="cache")
    p.add_argument("--model",default="../bge-m3")
    experiment(p.parse_args())
