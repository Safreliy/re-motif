"""Check both CPU segments of the 200 validation readout jobs."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from signal_val import DEPTHS,SEEDS,REPS,VALID,start,restore,table,digest,eval_batch,load


def audit(root,libraries,docs):
    folder = docs/"signal-val"
    journals = docs/"cpu-recovery"
    expected = [(key,seed,rep) for key in DEPTHS for seed in SEEDS for rep in REPS]
    filenames = [f"signal-{key}-{s}-{r}.json.gz" for key,s,r in expected]
    assert len(expected)==len(set(expected))==200
    assert set(filenames)==set(f.name for f in folder.glob("signal-*.json.gz"))
    _,_,held,query = eval_batch(root,None)
    marker = 0
    results = {}
    boundary = []
    for segment,count in (("before",29),("after",171)):
        logs = (journals/f"signal-{segment}.txt").read_text().splitlines()
        assert len(logs)==count
        elapsed = 0
        fingerprint = sha256()
        for line in logs:
            path,time = line.split()
            assert path==filenames[marker]
            name,seed,rep = expected[marker]
            record = load(folder/path)
            fingerprint.update(sha256((folder/path).read_bytes()).digest())
            anchor = load(docs/"address-val"/f"heads-{seed}-{rep}.json.gz")
            lib,sha = table(libraries,"hl",seed)
            _,_,support,ids = eval_batch(root,rep)
            assert not held&support
            for row in (record,anchor):
                assert (row["seed"],row["rep"],row["ids"],row["query"],row["library"])==(
                    seed,rep,ids,query,sha)
            net,full = start(lib,seed,rep,DEPTHS[name])
            prefix = digest(net.body.addr_logits,net.body.route_logits)
            assert record["name"]==name and record["steps"]==200
            assert record["start"]==digest(net.reals)==anchor["runs"]["hl_fp32"]["start"]
            assert record["prefix"]==prefix and record["init"]==full==anchor["runs"]["hl_fp32"]["init"]
            assert record["torch"]==anchor["torch"]==torch.__version__
            maps,mix = restore(b64decode(record["packet"],validate=True))
            assert mix==(name=="mix") and len(maps)==len(VALID)
            for row in maps:
                assert (row["W"],row["L"],row["K"],row["M"],row["C"])==(64,DEPTHS[name],16,8,5)
                assert row["hier"] and row["train_head"] and row["route"]=="learned"
                for k in ("bank","defs"):
                    np.testing.assert_array_equal(lib[k].numpy(),row[k])
            if marker in (28,29):
                boundary.append(dict(key=path,initial_map=full,head=record["start"],source=sha))
            assert round(record["elapsed"],3)==float(time)
            elapsed += record["elapsed"]
            marker += 1
        results[segment] = dict(count=count,steps=count*200,elapsed=elapsed,
                                packet_hash_list_sha256=fingerprint.hexdigest())
    assert marker==200
    return dict(segments=results,boundary=boundary,max_unrecorded_steps=200,
                training_sha256=sha256(Path(__file__).with_name("signal_val.py").read_bytes()).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic3"))
    args = p.parse_args()
    torch.set_num_threads(1)
    r = audit(args.root,args.libraries,args.docs)
    (args.docs/"cpu-recovery/signal.json").write_text(json.dumps(r,indent=2)+"\n")
