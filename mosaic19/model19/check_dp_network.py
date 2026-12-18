"""Audit the DP6/B7/K176 comparison against manifests and the first K176 run."""
import hashlib
import json
import sys
from pathlib import Path


def check(roots):
    def raw(name):
        return next(root/name for root in roots if (root/name).is_file()).read_bytes()

    run = json.loads(raw("network_dp176.json"))
    ref = json.loads(raw("network_full176.json"))
    assert run["tokenizer"] == ref["tokenizer"]
    for key,name in (("dp_sha256","dp_plan.json"),("dp_calibration_sha256","dp_calibration.json")):
        assert run[key] == hashlib.sha256(raw(name)).hexdigest()
    layers = {str(i) for i in range(40)}
    assert set(run["configs"]) == {"dp6","b7","bank40"}
    assert run["configs"]["dp6"] == {i:{"dp":6} for i in layers}
    banks = {}
    for model,name in (("b7","banks_B7_0_40.json"),("bank40","banks_all_K176_q4x131_0_40.json")):
        manifest = json.loads(raw(name))
        assert set(manifest) == layers
        assert run["configs"][model] == {i:r["path"] for i,r in manifest.items()}
        banks.update({r["path"]:r["sha256"] for r in manifest.values()})
    assert len(banks)==80 and banks==run["sha256"]
    for group,prior,n in ((run,ref,17),(run["prose"],ref["prose"],4)):
        assert group["data"] == prior["data"] and len(group["rows"])==n
        assert len({r["token_sha256"] for r in group["rows"]})==n
        for r,p in zip(group["rows"],prior["rows"],strict=True):
            assert all(r[k]==p[k] for k in ("id","domain","token_sha256"))
            assert all(r["metrics"][k]==p["metrics"][k] for k in ("teacher","bank40"))
            assert set(r["metrics"])=={"teacher","bank40","dp6","b7"}
            assert all(m["targets"]==255 for m in r["metrics"].values())
    print("80 bank hashes, DP6 plan and calibration, 21 paired documents and reference metrics match")


if __name__=="__main__":
    check(list(map(Path,sys.argv[1:])))
