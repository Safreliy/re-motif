"""Reconstruct all hard readouts and measure activations at validation queries."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
import torch

import data
from export import compile_graph, predict
from head_bits import unpack
from signal_val import (DEPTHS, REPS, SEEDS, VALID, bits, digest, eval_batch, load,
                        restore, start, table)
from stats import interval


def replay(row,x,mix):
    """Recompute from decoded discrete addresses, without optimization state."""
    states = [x]
    if row["L"]:
        trace = []
        predict(compile_graph(row),x,trace)
        states.extend(t["out"] for t in trace)
    h = (x+states[-1])/np.sqrt(np.float32(2)) if mix else states[-1]
    z = h@row["head"]+row["bias"]
    rms = lambda a:float(np.sqrt(np.square(a[:500],dtype=np.float64).mean()))
    return z.argmax(1),[rms(a) for a in states],[float(100*(np.abs(a[:500])>=.95).mean())
                                                    for a in states[1:]],rms(h)


def run(root,folder,base,out):
    depths = {"d0":0,"d8":8,**DEPTHS}
    assert len(list(out.glob("signal-*.json.gz")))==200
    make = lambda:np.full((4,10,5),np.nan)
    score = {k:make() for k in depths}
    supports = {k:make() for k in depths}
    raw = {k:[] for k in depths}
    diffs = []
    steps = packets = 0
    elapsed = 0.
    q,yq,query_pixels,query = eval_batch(root,None)
    classes = [data.classes(root,"cifar",k) for k in VALID]
    for s,seed in enumerate(SEEDS):
        lib,sha = table(folder,"hl",seed)
        for rep in REPS:
            x,y,pixels,ids = eval_batch(root,rep)
            assert not pixels&query_pixels
            old = load(base/f"heads-{seed}-{rep}.json.gz")
            key = (seed,rep,sha,ids,query)
            assert (old["seed"],old["rep"],old["library"],old["ids"],old["query"])==key
            for name,depth in depths.items():
                net,init = start(lib,seed,rep,depth or 8)
                mix = name=="mix"
                if name in DEPTHS:
                    r = load(out/f"signal-{name}-{seed}-{rep}.json.gz")
                    assert (r["seed"],r["rep"],r["library"],r["ids"],r["query"])==key
                    assert r["name"]==name
                    assert r["prefix"]==digest(net.body.addr_logits,net.body.route_logits)
                    blob = b64decode(r["packet"],validate=True)
                    rows,flag = restore(blob)
                    assert flag==mix
                    steps += r["steps"]
                    elapsed += r["elapsed"]
                else:
                    r = old["runs"]["hl_fp32" if depth else "direct_fp32"]
                    blob = b64decode(r["packet"],validate=True)
                    rows = unpack(blob)
                assert (r["start"],r["init"],r["steps"])==(digest(net.reals),init if depth else None,200)
                assert len(rows)==4 and len(blob)*8==bits(depth,4)
                packets += 1
                for j,row in enumerate(rows):
                    assert row["L"]==depth
                    np.testing.assert_array_equal(row.get("class_ids",row.get("classes")),classes[j])
                    if depth:
                        for k in ("bank","defs"):
                            np.testing.assert_array_equal(row[k],lib[k].numpy())
                    a,b,c,d = replay(row,np.concatenate((q[j].numpy(),x[j].numpy())),mix)
                    raw[name].append((b,c,d))
                    for pred,true,corr,sparse,cube in (
                            ("pred",yq[j],"correct",a[:500],score),
                            ("support_pred",y[j],"support",a[500:],supports)):
                        z = np.asarray(r[pred][j])
                        assert z.shape==sparse.shape and (z==true.numpy()).sum()==r[corr][j]
                        cube[name][j,s,rep] = r[corr][j]*100/len(z)
                        if np.any(z!=sparse):
                            diffs.append([name,seed,rep,VALID[j],pred,int((z!=sparse).sum())])
    assert steps==40000 and packets==300
    summary = {}
    for name,depth in depths.items():
        rms,saturated,readout = zip(*raw[name])
        summary[name] = dict(query=interval(score[name]),support=interval(supports[name]),
            bits={n:bits(depth,n) for n in (1,16,100)},rms=np.mean(rms,axis=0).tolist(),
            saturation_percent=np.mean(saturated,axis=0).tolist(),rms_readout=float(np.mean(readout)))
    contrasts = {k+"-d0":interval(score[k]-score["d0"],6) for k in depths if k!="d0"}
    contrasts["mix-d8"] = interval(score["mix"]-score["d8"],6)
    return dict(methods=summary,contrasts=contrasts,steps=steps,elapsed=elapsed,packets=packets,
                replayed=packets*2400,sparse_differences=diffs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("libraries",type=Path)
    p.add_argument("--base",type=Path,default=Path("docs/mosaic3/address-val"))
    p.add_argument("--out",type=Path,default=Path("docs/mosaic3/signal-val"))
    args = p.parse_args()
    torch.set_num_threads(1)
    result = run(args.root,args.libraries,args.base,args.out)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
