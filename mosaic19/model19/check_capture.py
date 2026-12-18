"""Check activation receipts, registry and preregistered four-layer selection."""
import json
import math
import statistics
import sys
from pathlib import Path


def verify(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    registry = {r["path"]:r for r in map(json.loads,(root/"registry.jsonl").read_text("utf-8-sig").splitlines())}
    rows = read("teacher_all.json")
    lookup = {(r["layer"],r["split"]):r for r in rows}
    assert len(rows)==len(lookup)==120
    for i in range(40):
        for split,n in [("train",8),("calibration",4),("dev",4)]:
            r = lookup[i,split]
            rec = registry[f"data/L{i:02}_{split}.pt"]
            assert (rec["sha256"],rec["bytes"])==(r["sha256"],r["bytes"])
            assert r["identity_max_abs"]==0 and r["docs"]==n and r["tokens"]==256*n
            assert len(r["counts"])==256 and sum(r["counts"])==8*r["tokens"]
    for source in read("ops_source.json")["shards"]:
        rec = registry[source["path"]]
        assert all(rec[k]==source[k] for k in ("bytes","sha256"))
    seq = {r["doc"]:r for r in read("ops_sequences.json")}
    replay = read("ops_replay40.json")
    assert replay["depth"]==40 and [d["doc"] for d in replay["docs"]]==[300000,350000]
    for doc in replay["docs"]:
        assert doc["token_sha_i32"]==seq[doc["doc"]]["token_sha_i32"]
        assert doc["equal"] and doc["max_abs"]==[0]*40
        assert doc["metrics"]["teacher"]==doc["metrics"]["stream"]
        assert doc["metrics"]["stream"]["targets"]==255 and doc["metrics"]["stream"]["kl_sum"]==0
    pilot = read("network_pilot.json")["rows"][0]
    assert pilot["id"]==300000 and pilot["metrics"]["teacher"]==replay["docs"][0]["metrics"]["teacher"]
    scores = {}
    selection = read("ops_selection.json")
    for k,q in ((176,131),(192,80)):
        errors = []
        for i in (0,3,20,37):
            name = f"L{i:02}_K{k}_S2_R0_all_q4x{q}"
            bank = read(f"bank_{name}.json")
            assert bank["bytes"]*3 <= 805502976
            for split in ("train","calibration","dev"):
                assert bank["inputs"][split]["sha256"]==lookup[i,split]["sha256"]
            errors.append(bank["trained"]["moe_nmse"])
        scores[k] = statistics.geometric_mean(errors)
        assert math.isclose(scores[k],selection["scores"][str(k)],rel_tol=1e-12)
    assert min(scores,key=scores.get)==selection["winner"]
    return dict(scores=scores,files=len(rows),bytes=sum(r["bytes"] for r in rows),
                pairs=sum(sum(r["counts"]) for r in rows))


if __name__=="__main__":
    print(verify(Path(sys.argv[1])))
