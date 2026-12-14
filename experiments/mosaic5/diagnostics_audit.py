"""Check pilot consistency and summarize acceptance statistics."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(folder, raw, methods):
    for task in ("c10", "c11"):
        baseline = None
        for method in methods:
            tag = method+"_"+task
            record = json.loads((folder/(tag+".json")).read_text())
            result = raw/(tag+"_100_0_0")
            log = json.loads(result.with_suffix(".json").read_text())
            assert record["sha256"] == log["pt_sha"]
            gpu = np.load(result.with_suffix(".npz"))
            if baseline is None:
                baseline = gpu
            for key in ("support_id","example_id","y"):
                np.testing.assert_array_equal(gpu[key],baseline[key])
            np.testing.assert_array_equal(record["ids"],gpu["example_id"])
            np.testing.assert_array_equal(record["y"],gpu["y"])
            np.testing.assert_array_equal(record["decisions"]["base"]["pred"],gpu["pred"])
            print(tag, "soft",record["soft"]["correct"],"hard",
                  [(k,v["correct"],v["changed"]) for k,v in record["decisions"].items()])
            z = record["patches"]["levels"]["level5"]
            print({k:round(v,7) if type(v)==float else v for k,v in z.items() if k != "patch_l1"})
            for mode in ("hard","soft"):
                arr = record["relation_"+mode]["both"]
                print(mode,[round(v["accuracy"]*100,2) for v in arr.values()],
                      "complete", round(arr["readout"]["complete"]*208))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("--folder",type=Path,default=Path("docs/mosaic5/diagnostics-a02"))
    p.add_argument("--methods",nargs="+",default=["static","local"])
    args = p.parse_args()
    audit(args.folder,args.raw,args.methods)
