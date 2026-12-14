"""Resolve the validation direct ternary head discrepancy, including exact pixel arithmetic."""
import argparse
from base64 import b64decode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

import data
from address_results import static
from address_val import REPS, SEEDS
from episode_val import VALID, eval_batch
from episodes import load
from head_bits import infer, unpack
from stats import interval


def check_codes(blob,j,row,classes):
    # Independent parser. Each task stores 5 label bytes followed by 325 two-bit
    # fields, low bits first, with six zero bits at the end.
    assert len(blob)==32+4*87 and blob[:4]==b"AH3\x02"
    at = 32+87*j
    assert list(blob[at:at+5])==list(classes)==list(row["classes"])
    word = int.from_bytes(blob[at+5:at+87],"little")
    assert not word>>650
    codes = np.array([(word>>(2*i))&3 for i in range(325)]).reshape(65,5)
    assert codes.max()<=2
    np.testing.assert_array_equal(codes,row["codes"])
    w = codes-1
    np.testing.assert_array_equal(w/8,np.vstack([row["head"],row["bias"]]))
    return w


def describe(z,classes):
    pred = int(z.argmax())
    return dict(logits=z.tolist(),pred=pred,fine=int(classes[pred]),
                gap=float(z[pred]-np.sort(z)[-2]),class4_minus_class0=float(z[4]-z[0]))


def run(root,base,support=False):
    size = 100 if support else 500
    pred_key = "support_pred" if support else "pred"
    field = "support" if support else "correct"
    classes = [data.classes(root,"cifar",k) for k in VALID]
    denominator = 3*16*255//2
    assert denominator==6120
    curves = {k:np.zeros((4,10,5)) for k in ("dense","numpy","fp64","exact","hl_l0")}
    stats = Counter()
    cases = []
    ties = []
    for rep in REPS:
        q,yq,_,ids_hash = eval_batch(root,rep if support else None)
        raw = [data.load(root,"cifar",k,"train",20,rep) if support else
               data.load(root,"cifar",k,"val") for k in VALID]
        exact_x = [p.astype(np.int64).reshape(size,3,8,4,8,4).sum(axis=(1,3,5)).reshape(size,64)
                   -denominator for p,_,_ in raw]
        for s,seed in enumerate(SEEDS):
            record = load(base/f"heads-{seed}-{rep}.json.gz")
            assert (record["seed"],record["rep"],record["ids" if support else "query"])==(seed,rep,ids_hash)
            control = record["runs"]["direct_ternary"]
            blob = b64decode(control["packet"],validate=True)
            rows = unpack(blob)
            dense = static(rows,q).numpy()
            for j,k in enumerate(VALID):
                p,y,ids = raw[j]
                np.testing.assert_array_equal(y,yq[j].numpy())
                x = q[j].numpy()
                w = check_codes(blob,j,rows[j],classes[j])
                n = exact_x[j]@w[:-1]+w[-1]*denominator
                scores = dict(dense=dense[j],numpy=infer(rows[j],x),
                    fp64=(x.astype(float)@w[:-1]+w[-1])/8,exact=n/(8*denominator))
                preds = {a:z.argmax(1) for a,z in scores.items()}
                np.testing.assert_array_equal(preds["dense"],control[pred_key][j])
                assert len(y)==size and (preds["dense"]==y).sum()==control[field][j]
                stats["checked_examples"] += len(y)
                stats["checked_fields"] += w.size
                tie = (n==n.max(1,keepdims=True)).sum(1)>1
                stats["exact_ties"] += int(tie.sum())
                for i in np.flatnonzero(tie):
                    ties.append(dict(seed=seed,rep=rep,task=k,id=int(ids[i]),actual=int(y[i]),
                                     pred={a:int(v[i]) for a,v in preds.items()}))
                curves["hl_l0"][j,s,rep] = record["runs"]["hl_l0"][field][j]*100/size
                for a,pred in preds.items():
                    curves[a][j,s,rep] = float((pred==y).sum())*100/size
                    diff = pred!=preds["exact"]
                    stats[a+"_tie_errors"] += int((tie&diff).sum())
                    stats[a+"_non_tie_errors"] += int((~tie&diff).sum())
                    stats[a+"_changes_vs_dense"] += int((pred!=preds["dense"]).sum())
                for i in np.flatnonzero(preds["dense"]!=preds["numpy"]):
                    cases.append(dict(task=k,seed=seed,rep=rep,query_position=int(i),
                        train_id=int(ids[i]),pixel_sha256=sha256(p[i].tobytes()).hexdigest(),
                        input_sha256=sha256(x[i].tobytes()).hexdigest(),classes=list(map(int,classes[j])),
                        actual=int(y[i]),actual_fine=int(classes[j][y[i]]),
                        packet_sha256=sha256(blob).hexdigest(),codes=(w+1).tolist(),
                        numerators=n[i].tolist(),denominator=8*denominator,
                        scores={a:describe(z[i],classes[j]) for a,z in scores.items()}))
    baseline = curves.pop("hl_l0")
    assert stats["checked_examples"]==200*size and stats["checked_fields"]==65000
    return dict(stats=stats,cases=cases,ties=ties,
                accuracy={a:float(z.mean()) for a,z in curves.items()},
                contrasts={a:interval(baseline-z,13) for a,z in curves.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/address-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.root,args.base)
    result["support"] = run(args.root,args.base,True)
    (args.base/"precision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["stats"],result["accuracy"])
    for c in result["cases"]:
        print(c["train_id"],c["classes"],c["actual"],c["numerators"],c["scores"])
