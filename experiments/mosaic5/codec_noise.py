"""Join a16 global-vs-probe to a15 and the post-search intervention."""
from pathlib import Path
import argparse
import json
import numpy as np


def compare(raw, after):
    report={}
    with np.load(after) as saved:
        for model in ("static","frequency"):
            modes={}
            for mode in ("full","fixed","near","random"):
                rows=[]
                for file in sorted(raw.glob(f"{model}_{mode}_c*.npz")):
                    stem=file.stem.removeprefix(f"{model}_{mode}_")
                    with np.load(file) as base, np.load(raw/f"{model}_{mode}_probe_{stem}.npz") as probed:
                        for key in ("example_id","support_id","y"):
                            np.testing.assert_array_equal(base[key],probed[key])
                        p,q=base["pred"],probed["pred"]
                        row=dict(id=stem,n=len(p),before=int((p!=q).sum()),
                                 correct=int((p==base["y"]).sum()),probe_correct=int((q==base["y"]).sum()))
                        if mode=="full":
                            np.testing.assert_array_equal(p,saved[f"{model}_{stem}_original32"])
                            row["after"]=int((p!=saved[f"{model}_{stem}_noise32"]).sum())
                        rows.append(row)
                assert len(rows)==18
                modes[mode]=dict(n=sum(r["n"] for r in rows), before=sum(r["before"] for r in rows),rows=rows)
                if mode=="full":
                    modes[mode]["after"]=sum(r["after"] for r in rows)
            report[model]=modes
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("a16",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--pred",type=Path,default=Path("docs/mosaic5/codec-precision.npz"))
    args=parser.parse_args()
    result=compare(args.a16,args.pred)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
