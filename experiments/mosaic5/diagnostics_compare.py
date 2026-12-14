"""Join the spatial and isolated execution plans after modal-map fitting."""
import argparse
import json
from pathlib import Path
import numpy as np


def check(args):
    for task in ("c10","c11"):
        ids = None
        metadata = None
        for method in ("frequency","static"):
            for local in (False,True):
                stem = ("local_"+method if local else method+args.suffix)+"_"+task
                raw = (args.local if local else args.spatial)/(stem+"_100_0_0")
                rec = json.loads((args.folder/(stem+".json")).read_bytes())
                metadata_row = json.loads(raw.with_suffix(".json").read_bytes())
                assert metadata_row["pt_sha"] == rec["sha256"]
                assert metadata_row["split"]=="validation"
                assert metadata_row.get("finish", metadata_row.get("window",{}).get("mode"))=="modal"
                assert metadata_row["spatial"] != local
                assert metadata_row["growth"] == (method=="frequency")
                schedule = [metadata_row[k] for k in ("head_sha","sampled_sha","aug_sha")]
                assert all(schedule)
                if metadata is None:
                    metadata = schedule
                assert schedule==metadata
                with np.load(raw.with_suffix(".npz")) as pred:
                    indices = {k:pred[k] for k in ("support_id","y","example_id")}
                    if ids is None:
                        ids = indices
                    for k,v in ids.items():
                        np.testing.assert_array_equal(v,indices[k])
                    np.testing.assert_array_equal(rec["ids"],indices["example_id"])
                    np.testing.assert_array_equal(rec["y"],indices["y"])
                    np.testing.assert_array_equal(rec["decisions"]["base"]["pred"],pred["pred"])
                node = rec["patches"]["levels"]["level5"]
                q=rec["relation_hard"]["both"]["readout"]
                print(stem,node["node"],round(node["mixed"],6),node["reachable"],
                      round(node["gradient_a"],4),round(node["gradient_b"],4),
                      [(k,v["correct"],v["changed"]) for k,v in rec["decisions"].items()],
                      round(q["accuracy"]*100,3),round(q["complete"]*208))
                if local:
                    assert node["reachable"] <= 48 and abs(node["mixed"])<1e-4
                    assert q["complete"]==0 and not rec["decisions"]["within"]["changed"]
                else:
                    assert node["reachable"]==node["input_nonzero"]==3072
                    assert min(node["gradient_a"],node["gradient_b"],abs(node["mixed"]))>1e-4
                    assert q["accuracy"]>.75 and q["complete"]>0
                    assert rec["decisions"]["within"]["changed"]>0


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("spatial","local","folder"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--suffix",default="_modal")
    check(parser.parse_args())
