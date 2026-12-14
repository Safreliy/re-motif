"""Compare independently trained controls in source-only and validation-only runs."""
import argparse
from base64 import b64decode
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .entropy_codec import transcode
    from .export import pack,unpack
    from .head_bits import unpack as read_ah3
else:
    from entropy_codec import transcode
    from export import pack,unpack
    from head_bits import unpack as read_ah3


def read(path):
    buf = path.read_bytes()
    return json.loads(gzip.decompress(buf) if path.suffix==".gz" else buf)


def compare_source(root):
    counts = Counter()
    mismatches = []
    for seed in range(110,118):
        old = read(root/"probe"/f"rotate-hl-{seed}.json")
        for rep in range(3):
            labels = old["pairs"][rep]["original"]
            skip = read(root/"skip"/f"skip-{seed}-{rep}.json.gz")
            branch = skip["runs"]["B"]
            record = read(root/"address-head"/f"heads-{seed}-{rep}.json.gz")
            addr = record["records"]["hl_fp32"]
            blob = (root/"address-head"/f"hl_fp32-{seed}-{rep}.ah3").read_bytes()
            assert sha256(blob).hexdigest()==addr["packet"]
            assert skip["samples"]==record["samples"]
            for j,row in enumerate(read_ah3(blob)):
                flags = {}
                counts["maps"]+=1
                for key in ("indices","routes","head","bias"):
                    flags[key] = np.array_equal(row[key],branch["maps"][j][key])
                flags["library"] = (np.array_equal(row["bank"],old["bank"]) and
                                    np.array_equal(row["defs"],old["definitions"]["old"]))
                flags["three_correct"] = labels["correct"][j]==branch["correct"][j]==addr["correct"][j]
                flags["three_train"] = (round(100*labels["support_acc"][j]) ==
                                          branch["support"][j]==addr["train"][j])
                for field,source,target in (("query","pred","predictions"),
                                            ("support","support_pred","support")):
                    a,b = branch[source][j],addr[target][j]
                    counts[field+"_total"] += len(a)
                    counts[field+"_same"] += int(np.sum(np.equal(a,b)))
                    flags[field+"_sha"] = sha256(bytes(a)).digest()==sha256(bytes(b)).digest()
                for key,flag in flags.items():
                    counts[key]+=int(flag)
                if not all(flags.values()):
                    mismatches.append([seed,rep,j+8,[k for k,v in flags.items() if not v]])
    return dict(counts=counts,mismatches=mismatches)


def compare_validation(root):
    counts = Counter()
    mismatches = []
    for seed in range(200,205):
        for method in ("fl","hl"):
            val = read(root/"local-ste"/f"val-{method}-{seed}.json.gz")
            rate = read(root/"rate-val"/f"rate-{method}-{seed}-0-0.json.gz")
            assert rate["weight"]==0 and rate["rep"]==0
            for j,row in enumerate(val["rows"]):
                k = j+12
                counts["maps"]+=1
                base = read(root/"local-ste"/f"changes-{method}-{seed}-{k}.json.gz")
                assert (base["ids"],base["query_ids"])==(rate["ids"][j],rate["query"][j])
                pkt = rate["packets"][j]
                raw,_ = transcode(b64decode(pkt["data"]),True)
                assert sha256(raw).hexdigest()==pkt["sha"] and pkt["task"]==k
                restored, = unpack(raw)
                # The class dictionary is metadata common to both training programs.
                independent = pack([dict(row,class_ids=restored["class_ids"])])
                flags = dict(full_nm3=raw==independent,
                             query_correct=base["query_correct"]==rate["correct"][j],
                             support_correct=base["correct"]==rate["support"][j])
                for key in ("bank","routes","indices","head","bias"):
                    flags[key] = np.array_equal(restored[key],row[key])
                if method=="hl":
                    counts["hierarchical"]+=1
                    flags["defs"] = np.array_equal(restored["defs"],row["defs"])
                for key,flag in flags.items():
                    counts[key]+=int(flag)
                if not all(flags.values()):
                    mismatches.append([seed,method,k,[k for k,v in flags.items() if not v]])
    return dict(counts=counts,mismatches=mismatches)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args = p.parse_args()
    result = dict(source=compare_source(args.root),validation=compare_validation(args.root))
    print(json.dumps(result,indent=2))
