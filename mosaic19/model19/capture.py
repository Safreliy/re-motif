"""Record real routed expert outputs. No shared branch, no residual."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import torch
from torch.nn import functional as F


def capture(module, args, output):
    x, ids, p = args
    y = x.new_empty((*ids.shape, x.size(-1)))
    # Match the slot-major traversal and BF16 accumulation order in Transformers.
    check = torch.zeros_like(output)
    for i in range(module.num_experts):
        slot, tok = torch.where(ids.T == i)
        if tok.numel() == 0:
            continue
        gate, up = F.linear(x[tok],module.gate_up_proj[i]).chunk(2,-1)
        values = F.linear(F.silu(gate)*up,module.down_proj[i])
        y[tok,slot] = values
        check.index_add_(0,tok,values*p[tok,slot,None])
    torch.testing.assert_close(check,output,rtol=0,atol=0)
    if not torch.isfinite(y).all() or ids.min()<0 or ids.max()>=module.num_experts:
        raise ValueError("Invalid routed outputs")
    return dict(x=x.cpu(),ids=ids.cpu(),p=p.float().cpu(),y=y.cpu())


def save(rows, layer, split, path, verify_existing=False):
    data = {k:torch.cat([r[k] for r in rows]) for k in ("x","ids","p","y","pos","token")}
    data.update(layer=layer, doc=[d for r in rows for d in r["doc"]])
    file = path/f"L{layer:02}_{split}.pt"
    tmp = file.with_suffix(".tmp")
    if verify_existing and file.exists():
        old = torch.load(file,map_location="cpu",weights_only=True)
        for k,v in data.items():
            if isinstance(v,torch.Tensor):
                torch.testing.assert_close(old[k],v,rtol=0,atol=0)
            elif old[k]!=v:
                raise ValueError(f"Mismatched {k} in {file}")
    else:
        size = sum(v.nbytes for v in data.values() if isinstance(v,torch.Tensor))
        if shutil.disk_usage(path).free < 12*2**30 + size + 2**24:
            raise OSError("12 GiB reserve reached")
        torch.save(data,tmp)
        tmp.replace(file)
    with file.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    return dict(layer=layer,split=split,sha256=sha,bytes=file.stat().st_size,
                tokens=len(data["x"]),docs=len(rows),identity_max_abs=0,
                counts=data["ids"].flatten().bincount(minlength=256).tolist(),
                rms=data["y"].float().square().mean().sqrt().item())


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers",type=int,nargs="+",default=[0])
    parser.add_argument("--all-layers",action="store_true",help="All 40 layers; verify any existing pairs")
    parser.add_argument("--splits",nargs="+",default=["train","calibration","dev"])
    parser.add_argument("--limits",nargs="+",type=int,default=[8,4,4])
    parser.add_argument("--tag",default="pilot")
    parser.add_argument("--prefix", nargs="*", default=[], help="layer=checkpoint ...")
    parser.add_argument("--output",type=Path,default=Path("data"))
    args = parser.parse_args()
    if args.all_layers:
        args.layers = list(range(40))
    prefix = {int(i):f for i,f in (v.split("=",1) for v in args.prefix)}
    if prefix:
        if args.output.resolve()==Path("data").resolve() or max(prefix)>=min(args.layers):
            parser.error("Use separate output and capture strictly after changed layers")
    args.output.mkdir(parents=True,exist_ok=True)
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    path = Path("data")
    t = Teacher()
    docs = []
    for split,limit in zip(args.splits,args.limits,strict=True):
        lines = (path/f"{split}.jsonl").read_text("utf-8-sig").splitlines()
        for line in lines[:limit]:
            item = json.loads(line)
            assert item["split"]==split
            ids = torch.tensor(tok.encode(item["text"],add_special_tokens=False).ids[:256])[None,:]
            docs.append((split,str(item["id"]),ids))
    states = [t.embed(ids).cpu() for _,_,ids in docs]
    metrics = []
    for i in range(max(args.layers)+1):
        layer = t.layer(i)
        if i in prefix:
            from mosaic19.bank import Bank
            layer.mlp.experts = Bank(prefix[i])
        print("loaded",i,flush=True)
        rows = {split:[] for split in args.splits}
        if i in args.layers:
            def hook(m,a,o):
                row = capture(m,a,o)
                row.update(pos=torch.arange(ids.numel()),token=ids.flatten(),doc=[doc]*ids.numel())
                rows[split].append(row)
            handle = layer.mlp.experts.register_forward_hook(hook)
        for j,(split,doc,ids) in enumerate(docs):
            states[j] = t.step(layer,states[j].to(t.device),ids).cpu()
        if i in args.layers:
            handle.remove()
            for split in args.splits:
                metrics.append(save(rows[split],i,split,args.output,args.all_layers))
                print(split,metrics[-1]["tokens"],metrics[-1]["sha256"],flush=True)
            summary = Path(f"summaries/teacher_{args.tag}.json")
            tmp = summary.with_suffix(".tmp")
            tmp.write_text(json.dumps(metrics))
            tmp.replace(summary)
        del layer,rows


if __name__ == "__main__":
    main()
