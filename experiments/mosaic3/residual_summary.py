"""Validate training, packets, readout costs and paired residual contrasts."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import torch

import data
from export import compile_graph
from head_bits import budget, infer, unpack
from residual_val import (NEW,SEEDS,REPS,VALID,anchors,decode,digest,eval_batch,initialize,
                          load,rotate,table)
from stats import interval


def reconstruct(row,x,each):
    layers,w,b = compile_graph(row)
    h = x
    for step,src,first,second in layers:
        ports = np.stack((h,h[:,src]),axis=-1)
        mid = np.tanh(np.einsum("nwi,woi->nwo",ports,first))
        parts = np.einsum("nwi,woi->nwo",mid,second)
        y = np.tanh(parts[:,:,0]+np.roll(parts[:,:,1],step,axis=1))
        h = (h+y)/np.sqrt(np.float32(2)) if each else y
    if not each:
        h = (h+x)/np.sqrt(np.float32(2))
    return h@w+b


def run(root,folder,base,out,*,seeds=SEEDS):
    variants = ("d0","d8","mix","layer","rms")
    modes = ("fp32","fixed")
    query = {(m,v):np.full((4,len(seeds),5),np.nan) for m in modes for v in variants}
    support = {k:np.full_like(cube,np.nan) for k,cube in query.items()}
    q,yq,query_pixels,held = eval_batch(root,None)
    labels = [data.classes(root,"cifar",k) for k in VALID]
    elapsed = steps = count = 0
    errors = []
    expected = set()
    for s,seed in enumerate(seeds):
        src,sha = table(folder,"hl",seed)
        alternative = rotate(src,seed)
        for rep in REPS:
            x,y,pixels,ids = eval_batch(root,rep)
            assert not pixels&query_pixels
            a,b = anchors(base,seed,rep,sha)
            assert (a["ids"],a["query"])==(b["ids"],b["query"])==(ids,held)
            for mode in modes:
                net = initialize(seed,rep,src,mode)
                init = digest(net.body.addr_logits,net.body.route_logits)
                head = digest(net.matrix())
                for variant in variants:
                    new = (mode,variant) in NEW
                    lib = alternative if variant=="rms" else src
                    hl = variant!="d0"
                    if new:
                        path = out/f"res-{mode}-{variant}-{seed}-{rep}.json.gz"
                        expected.add(path)
                        r = load(path)
                        assert (r["mode"],r["variant"],r["seed"],r["rep"])==(mode,variant,seed,rep)
                        assert (r["library"],r["ids"],r["query"])==(sha,ids,held)
                        assert r["bank_hash"]==digest(lib["bank"],lib["defs"])
                        steps += r["steps"]
                        elapsed += r["elapsed"]
                    elif variant=="mix":
                        r = b
                    else:
                        r = a["runs"][("hl_" if hl else "direct_")+mode]
                    assert r["start"]==head and r["init"]==(init if hl else None)
                    assert r["steps"]==(200 if hl or mode=="fp32" else 0)
                    blob = b64decode(r["packet"],validate=True)
                    assert len(blob)*8==budget(hl,mode,4,2)["total"]
                    if variant in ("d0","d8"):
                        rows = unpack(blob)
                    else:
                        rows,each = decode(blob)
                        assert each==(variant!="mix")
                        assert all(v["train_head"]==(mode=="fp32") for v in rows)
                    assert len(rows)==4
                    count += 1
                    for j,row in enumerate(rows):
                        assert row["L"]==8*hl
                        np.testing.assert_array_equal(row.get("class_ids",row.get("classes")),labels[j])
                        if hl:
                            for k in ("defs","bank"):
                                np.testing.assert_array_equal(row[k],lib[k].numpy())
                        if mode=="fixed":
                            np.testing.assert_array_equal(row["head"],net.matrix()[j,:-1].numpy())
                            assert not np.any(row["bias"])
                        inputs = np.concatenate((x[j].numpy(),q[j].numpy()))
                        z = (infer(row,inputs) if variant in ("d0","d8")
                             else reconstruct(row,inputs,each))
                        for p,c,target,storage,outcome in (
                            ("support_pred","support",y[j],support,z[:100]),
                            ("pred","correct",yq[j],query,z[100:])):
                            pred = np.array(r[p][j])
                            assert pred.shape==(len(target),)
                            assert (pred==target.numpy()).sum()==r[c][j]
                            storage[mode,variant][j,s,rep] = 100*r[c][j]/len(pred)
                            for i in np.flatnonzero(pred!=outcome.argmax(-1)):
                                errors.append([mode,variant,seed,rep,VALID[j],p,int(i),int(pred[i]),
                                               int(outcome[i].argmax()),new])
    if seeds==SEEDS:
        assert set(out.glob("res-*.json.gz"))==expected and len(expected)==250
        assert steps==50000 and count==500
    detail = {}
    contrasts = {}
    for m in modes:
        detail[m] = {}
        for v in variants:
            detail[m][v] = dict(query=interval(query[m,v]),support=interval(support[m,v]),
                                cost={n:budget(v!="d0",m,n,2) for n in (1,16,100)})
            if v!="layer":
                contrasts[m+"_layer-"+v] = interval(query[m,"layer"]-query[m,v],8)
    return dict(methods=detail,contrasts=contrasts,elapsed=elapsed,steps=steps,
                packets=count,replayed=count*2400,sparse_differences=errors)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/residual-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.root,args.libraries,args.base,args.out)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
