"""Independent NumPy verification of z50 graph interventions, train only."""
import argparse
from collections import Counter
from pathlib import Path
import json
import random

import numpy as np
import data
import export
import replay


def permute(x,order):
    # Copy complete rectangles directly. Pixel order inside each tile is unchanged.
    def area(i):
        y=(i//32)*16+((i%16)//4)*4
        x=((i//16)%2)*16+(i%4)*4
        return (slice(None),slice(None),slice(y,y+4),slice(x,x+4))
    out=np.empty_like(x)
    for target,src in enumerate(order):
        out[area(target)]=x[area(src)]
    return out


def audit(args):
    tasks=json.loads((args.docs/"manifest.json").read_text())["tasks"]
    images=data.read(args.c100,"c100")[0]["train"]
    rng=random.Random(4021)
    within=sum([rng.sample(range(i,i+16),16) for i in range(0,64,16)],[])
    across=rng.sample(range(64),64)
    raw=json.loads(args.predictions.read_text())
    assert within==raw["within"] and across==raw["across"]
    cases={r["checkpoint"]:r for r in raw["rows"]}
    result={}
    for tag in ("f02","h02"):
        folder=args.validation/tag
        refs={r["sha256"]:r for r in map(json.loads,(args.ledger/(tag+".jsonl")).open())}
        for row in map(json.loads,(folder/"replay.jsonl").open()):
            spec=tasks[row["task"]]
            assert spec["split"]=="validation" and row["k"]==100
            ids=np.concatenate(spec["hold"])
            labels=np.repeat(np.arange(5),list(map(len,spec["hold"])))
            model=export.decode(*export.read_pair(folder,row["paths"]))
            ref=refs[row["checkpoint_sha256"]]
            record=cases[ref["checkpoint"]]
            infer,_=replay.prepare(model)
            def predict(x):
                return np.concatenate([infer(x[i:i+128]).argmax(1) for i in range(0,len(x),128)])
            x=replay.normalize(images[ids])
            baseline=np.asarray(ref["pred"])
            assert np.array_equal(baseline,predict(x))
            assert np.array_equal(x,permute(x,range(64)))
            for key,arr in (("within",permute(x,within)),("across",permute(x,across)),
                            ("rb",x[:,::-1]),("gray",np.repeat(x.mean(axis=1,keepdims=True),3,axis=1))):
                pred=predict(arr)
                gpu=np.asarray(record[key]["pred"])
                if key=="within":
                    assert np.array_equal(gpu,baseline)
                aggregate=result.setdefault("/".join([tag,row["method"],key]),Counter())
                aggregate.update(runs=1,n=len(ids),changed=int((baseline!=pred).sum()),
                                 correct=int((pred==labels).sum()),diff_gpu=int((gpu!=pred).sum()))
    assert len(result)==16 and all(r["n"]==37500 for r in result.values())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    base=Path("docs/mosaic4")
    p.add_argument("--docs",type=Path,default=base)
    p.add_argument("--ledger",type=Path,default=base/"raw")
    p.add_argument("--validation",type=Path,default=base/"report-validation")
    p.add_argument("--predictions",type=Path,default=base/"raw/z50/prefix.json")
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    print(json.dumps(audit(p.parse_args()),sort_keys=True,indent=2))

