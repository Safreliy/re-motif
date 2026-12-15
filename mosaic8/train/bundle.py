"""Losslessly separate one CE5r membership table from sparse per-domain calls.

Only the common group file and the selected delta are required alongside BGE.
The verification report is not read at deployment. Never overwrite source maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch

from .maps import FORMAT, REVISION


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GroupBank:
    def __init__(self, path):
        path = Path(path)
        self.sha256 = checksum(path)
        self.groups = torch.load(path,map_location="cpu",weights_only=True)

    def split(self, spec):
        if spec.get("format") != FORMAT or spec.get("revision") != REVISION:
            raise ValueError("unsupported base")
        if set(spec) != {"layers","domain","method","width","seed","revision","format"}:
            raise ValueError("only plain local maps with address and gain are supported")
        ids = sorted(spec["layers"])
        deltas, gains = [], []
        for i in ids:
            layer = spec["layers"][i]
            if set(layer)!={"route","gain","group"} or not torch.equal(layer["group"],self.groups[i]):
                raise ValueError("mismatched membership or additional private tensors")
            n = self.groups[i].numel()//spec["width"]
            if layer["route"].shape!=(n,) or layer["gain"].shape!=(n,):
                raise ValueError("wrong width")
            for j,source in enumerate(layer["route"].tolist()):
                if source//n != i:
                    raise ValueError("local maps only")
                if source!=i*n+j:
                    deltas.append((i*n+j,source))
            gains.append(layer["gain"])
        info = {k:spec[k] for k in ("revision","method","domain","width","seed")}
        return dict(info,format="m8.groupdelta.v1",group_sha256=self.sha256,ids=ids,
                    changed=deltas,gains=torch.stack(gains))

    def load(self,path):
        """Return a regular apply_map dictionary, borrowing group label tensors."""
        d = torch.load(path,map_location="cpu",weights_only=True)
        if d["format"]!="m8.groupdelta.v1" or d["group_sha256"]!=self.sha256:
            raise ValueError("wrong group table")
        layers = {}
        n = d["gains"].shape[-1]
        for i,gains in zip(d["ids"],d["gains"],strict=True):
            if self.groups[i].numel() != n*d["width"]:
                raise ValueError("wrong group dimensions")
            layers[i] = dict(group=self.groups[i],gain=gains,
                             route=torch.arange(i*n,(i+1)*n,dtype=torch.int16))
        for dst,src in d["changed"]:
            i,j=divmod(dst,n)
            if i != src//n:
                raise ValueError("invalid local source")
            layers[i]["route"][j]=src
        info = {k:d[k] for k in ("revision","method","domain","width","seed")}
        return dict(info,format=FORMAT,layers=layers)


def verify(a,b):
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError("fields differ")
        for key in a:
            verify(a[key],b[key])
    elif isinstance(a,torch.Tensor):
        if (a.dtype!=b.dtype or a.shape!=b.shape or
            not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))):
            raise ValueError("tensor bytes differ")
    elif a!=b:
        raise ValueError("metadata differ")


def build(groups,variants,seeds,out):
    out.mkdir(exist_ok=True,parents=True)
    table = out/"membership.pt"
    if table.exists() and checksum(table)!=checksum(groups):
        raise ValueError("output directory already contains a different grouping")
    if table.resolve()!=groups.resolve():
        shutil.copyfile(groups,table)
    bank = GroupBank(table)
    report = dict(shared_bytes=table.stat().st_size,group_sha256=bank.sha256,files={})
    for key in variants:
        for seed in seeds:
            original = Path(f"{key}.{seed}.pt")
            loaded = torch.load(original,map_location="cpu",weights_only=True)
            delta = bank.split(loaded)
            path = out/f"{original.parent.name}.{original.stem}.delta.pt"
            torch.save(delta,path,_use_new_zipfile_serialization=False)
            reopened = bank.load(path)
            verify(loaded,reopened)
            report["files"][path.name] = dict(source=original.as_posix(),seed=seed,
                                              domain=loaded["domain"],method=loaded["method"],
                                              original_bytes=original.stat().st_size,
                                              original_sha256=checksum(original),sha256=checksum(path),
                                              bytes=path.stat().st_size,lossless=True)
    (out/"bundle.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",type=Path,default=Path("ce/groups/contrast.pt"))
    p.add_argument("--variants",nargs="+",default=["ce/pg5r/both_contrast","ce/fiqa5r/both_contrast"])
    p.add_argument("--seeds",nargs="+",type=int,default=[81,82,83])
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    print(json.dumps(build(a.groups,a.variants,a.seeds,a.out),indent=2))
