"""For every mismatched local graph prediction, recheck the FP32 and FP64 margins."""
import argparse
from pathlib import Path
import json
import numpy as np
import data
import export
import replay
from export_merge import line_key


def margin(scores):
    ids = np.argsort(-scores,kind="stable")[:2]
    return dict(top=ids.tolist(),scores=scores[ids].tolist(),
                margin=float(scores[ids[0]]-scores[ids[1]]))


def run(args):
    tasks=json.loads((args.docs/"manifest.json").read_text())["tasks"]
    groups=json.loads((args.docs/"test.json").read_text())
    rows={}
    import torch
    torch.set_num_threads(2)
    for folder in args.jobs:
        for line in (folder/"replay.jsonl").read_text().splitlines():
            record=json.loads(line)
            if record["different"]:
                rows[line_key(record)]=folder,record
    values={}
    results=[]
    for file in args.ledger:
        for line in file.open():
            meta=json.loads(line)
            if line_key(meta) not in rows:
                continue
            folder,d=rows[line_key(meta)]
            if meta["sha256"]!=d["checkpoint_sha256"]:
                raise ValueError("Checkpoint ID mismatch")
            model=export.decode(*export.read_pair(folder,d["paths"]))
            name=tasks[d["task"]]["dataset"]
            if name not in values:
                values[name]=data.read(getattr(args,name),name)[0]["test"]
            ids=np.concatenate(groups[d["task"]])
            target=np.repeat(np.arange(len(groups[d["task"]])),list(map(len,groups[d["task"]])))
            net_change=0
            for i in d["different"]:
                first=(i//128)*128
                raw=values[name][ids[first:first+128]]
                scores=replay.infer(model,raw)[1][i-first]
                result={k:d[k] for k in ("method","task","k","seed","support","task_sha")}
                cpu=int(np.argmax(scores))
                gpu=meta["pred"][i]
                truth=int(target[i])
                change=int(cpu==truth)-int(gpu==truth)
                if cpu==gpu:
                    raise ValueError("Not a mismatch")
                net_change+=change
                result.update(rank=i,image=int(ids[i]),gpu=gpu,cpu=margin(scores),
                              cpu_class=cpu,true_class=truth,correct_change=change,
                              run_correct_cpu=d["correct"],run_correct_gpu=d["reference_correct"],
                              raw_file=file.name)
                if model["kind"]=="dag1":
                    fp64=dict(model,head=model["head"].astype("f8"),w=model["w"].astype("f8"))
                    # Keep the normalized FP32 input, change accumulation in the graph and readout.
                    result["cpu64"]=margin(replay.infer(fp64,raw)[1][i-first])
                results.append(result)
            if net_change!=d["correct"]-d["reference_correct"]:
                raise ValueError("Wrong count change")
    expected=sum(r["disagree"] for _,r in rows.values())
    if len(results)!=expected:
        raise ValueError(f"Missing mismatches, expected {expected} measurements")
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs",type=Path,nargs="+")
    p.add_argument("--ledger",type=Path,nargs="+",required=True)
    p.add_argument("--docs",type=Path,default=Path("docs/mosaic4"))
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    run(p.parse_args())
