"""Source-only leave-two-out manifest and RGB disjointness checks."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from audit import require, manifest, ROOT, MANIFEST_SHA
from data import read


def digest(rows):
    return sha256(json.dumps(rows,separators=(",",":")).encode("ascii")).hexdigest()


def flat(rows):
    return [v for group in rows for v in group]


def prepare(path):
    assignments = manifest(ROOT/"manifest.json")["tasks"]
    pixels,labels = read(path,"c100")
    hashes = [sha256(img).digest() for img in pixels["train"]]
    ids = [f"c{i:02}" for i in range(10)]
    tasks = {}
    for i,task in enumerate(ids):
        t = assignments[task]
        require(t["dataset"]=="c100" and t["split"]=="source","Non-source data")
        all_ids = flat(t["fit"])+flat(t["hold"])
        require(len(all_ids)==len(set(all_ids)), "Partition overlap")
        support = {str(k):{r:[row[:k] for row in t["support"][r]] for r in "012"} for k in (100,20)}
        exclusion = set(v for rows in support["100"].values() for v in flat(rows))
        query = []
        for c,hold,fit in zip(t["classes"],t["hold"],t["fit"],strict=True):
            require(len(hold)==50 and all(tuple(labels[j])==(i,c) for j in hold+fit),"Class labels")
            available = [j for j in fit if j not in exclusion]
            require(len(available)>=190,"Insufficient query")
            query.append(hold+available[:190])
        for k,reps in support.items():
            for rep,rows in reps.items():
                for j,row in enumerate(rows):
                    require(len(row)==len(set(row))==int(k) and set(row)<=set(t["fit"][j]),"Support")
                    require(row==support["100"][rep][j][:int(k)],"Paired support")
        require(len(set(flat(query)))==1200 and not (set(flat(query))&exclusion),"Query")
        hashes_by_role = dict(fit=digest(t["fit"]),hold=digest(t["hold"]),query=digest(query),
             support={k:{r:digest(rows) for r,rows in reps.items()} for k,reps in support.items()})
        tasks[task] = dict(query=query,support=support,sha256=hashes_by_role)
    blocks = []
    for i in range(5):
        recipients = ids[2*i:2*i+2]
        donors = [t for t in ids if t not in recipients]
        donor_ids = [j for t in donors for role in ("fit","hold") for j in flat(assignments[t][role])]
        recipient_ids = [j for t in recipients for role in ("fit","hold") for j in flat(assignments[t][role])]
        query = [j for t in recipients for j in flat(tasks[t]["query"])]
        supports = {j for t in recipients for r in "012" for j in flat(tasks[t]["support"]["100"][r])}
        def compare(a,b):
            id_overlap = len(set(a)&set(b))
            rgb_overlap = len({hashes[j] for j in a}&{hashes[j] for j in b})
            require(id_overlap==rgb_overlap==0, "Image leakage")
            return dict(id=id_overlap,rgb=rgb_overlap)
        require(len(query)==len({hashes[j] for j in query})==2400,"Query RGB duplicates")
        checks = dict(query_support=compare(query,supports),query_donor=compare(query,donor_ids),
                      support_donor=compare(supports,donor_ids),all_recipient_donor=compare(recipient_ids,donor_ids))
        blocks.append(dict(block=i,donors=donors,recipients=recipients,
            donor_rows=len(donor_ids),distinct_support_rows=len(supports),query_rows=len(query),overlap=checks))
    for a,b in combinations(blocks,2):
        require(len(set(a["donors"])&set(b["donors"]))==6,"Donor overlap")
    return dict(manifest=MANIFEST_SHA,tasks=tasks,blocks=blocks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(prepare(p.parse_args().archive),sort_keys=True,separators=(",",":")))
