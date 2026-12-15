"""Verify the actual shared bank and address controls before the paired E evaluation."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from .__main__ import sha, save_json
from .maps import FORMAT, REVISION


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(root):
    group_path = root/"groups"/"contrast.pt"
    groups = torch.load(group_path,map_location="cpu",weights_only=True)
    group_hash = sha(group_path)
    assert group_hash == "4ebfa56009c68473ed1a0907ef511db7f4afd2a6983ae70740348a77036fae4d"
    out = dict(revision=REVISION,group_sha256=group_hash,domains={})
    initial = {}
    for d in ("pg","fiqa"):
        folder = root/(d+"5r")
        report = read_json(folder/"summary.json")
        a = report["args"]
        assert not a.get("parent") and not a.get("compact")
        assert (a["changes"],a["width"],a["depth"])==(1,32,4)
        assert (a["objective"],a["kd"],a["anchor"],a["lr"])==("ce",1.,6.,.25)
        assert (a["negatives"],a["temp"],a["supervised"])==(24,.025,1.)
        hashes = {Path(k.replace("\\","/")).name:v for k,v in report["sha256"].items()}
        assert hashes["contrast.pt"]==group_hash
        assert hashes["pairs.jsonl"]==sha(folder/"pairs.jsonl")
        stats = dict(args=a,n_train=report["n_train"],summary_sha256=sha(folder/"summary.json"),
                     hashes=hashes,schedules={},maps={})
        out["domains"][d] = stats
        for seed in (81,82,83):
            schedule = folder/f"schedule.{seed}.json"
            assert len(read_json(schedule))==a["steps"]
            stats["schedules"][seed]=sha(schedule)
            for method in ("random","random_gain","both","gain","address"):
                name = f"{method}_contrast.{seed}"
                path = folder/(name+".pt")
                metrics = report["runs"][name]
                assert sha(path)==metrics["map_sha256"]
                assert metrics["train_steps"]==(0 if method=="random" else a["steps"])
                spec = torch.load(path,map_location="cpu",weights_only=True)
                assert spec["revision"]==REVISION and spec["format"]==FORMAT
                assert (spec["seed"],spec["domain"],spec["method"])==(seed,d,method)
                assert set(spec["layers"])==set(range(20,24))
                changes,delta = {},[]
                for i,layer in spec["layers"].items():
                    assert torch.equal(groups[i],layer["group"])
                    assert torch.equal(torch.bincount(groups[i].long()),torch.full((128,),32))
                    if method!="gain":
                        route = layer["route"].long()
                        assert bool((route // 128==i).all())
                        slots = torch.where(route != torch.arange(128)+128*i)[0].tolist()
                        assert len(slots)==1
                        j = slots[0]
                        changes[i] = [128*i+j,int(route[j])]
                    if method not in ("address","random"):
                        assert layer["gain"].shape==(128,)
                        assert torch.isfinite(layer["gain"]).all()
                        delta.append(float((layer["gain"].float()-1).abs().mean()))
                if method in ("random","random_gain"):
                    assert initial.setdefault(seed,changes)==changes
                stats["maps"][name] = dict(sha256=sha(path),bytes=path.stat().st_size,
                                          n_trainable=metrics["n_trainable"],steps=metrics["train_steps"],
                                          changed_global_ids=changes,mean_abs_gain_delta=delta)
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("ce"))
    p.add_argument("--out",type=Path,default=Path("ce/verified_cycle.json"))
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    save_json(args.out,check(args.root))
    print(args.out,sha(args.out))
