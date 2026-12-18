"""Paired document bootstrap on the operator's L00 residual replay."""
import csv
import json
import random
import sys
from pathlib import Path


def compare(data):
    by_id = {}
    for r in data["rows"]:
        key = r["doc"]
        group = by_id.setdefault(key,{})
        assert r["model"] not in group
        group[r["model"]] = r
    for group in by_id.values():
        for row in group.values():
            assert all(row[k]==group["teacher"][k] for k in ("n","token_sha","norm2","source"))
        assert not any(group["repeat"]["err2"])
    tech = sorted(k for k,g in by_id.items() if g["teacher"]["source"]=="data")
    books = sorted(set(by_id)-set(tech))
    for split,ids in (("pilot",tech[:4]),("tech",tech),("tech_after_pilot",tech[4:]),("prose",books)):
        for i,field in enumerate(data["fields"]):
            def score(name,doc_ids):
                return sum(by_id[k][name]["err2"][i] for k in doc_ids)/sum(by_id[k]["teacher"]["norm2"][i] for k in doc_ids)
            rng = random.Random(1919)
            diffs = []
            for _ in range(5000):
                sample = rng.choices(ids,k=len(ids))
                diffs.append(score("k176",sample)-score("k192",sample))
            diffs.sort()
            yield dict(split=split,field=field,n=len(ids),**{name:score(name,ids) for name in
                       ("k176","k192","q2_upgrade138","k176_cap8","k192_cap8")},
                       delta176_192=score("k176",ids)-score("k192",ids),
                       low=diffs[125],high=diffs[4874],
                       wins176=sum(by_id[k]["k176"]["err2"][i]<by_id[k]["k192"]["err2"][i] for k in ids))


if __name__=="__main__":
    rows = list(compare(json.loads(Path(sys.argv[1]).read_bytes())))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
