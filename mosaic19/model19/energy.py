"""Calibration-only sum of p²||y||² per expert. Keep one document at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from .capture import capture


def reduce_energy(row, experts=256):
    norm = row["y"].float().square().sum(-1,dtype=torch.float64)
    weight = row["p"].double().square()*norm
    ids = row["ids"].flatten()
    return ids.bincount(weight.flatten(),minlength=experts),ids.bincount(minlength=experts)


@torch.inference_mode()
def main():
    from tokenizers import Tokenizer
    from .teacher import Teacher
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth",type=int,default=40)
    parser.add_argument("--output",type=Path,default=Path("summaries/energy.json"))
    args = parser.parse_args()
    t = Teacher()
    assert 1<=args.depth<=t.config.num_hidden_layers
    tokenizer = Tokenizer.from_file("model/tokenizer.json")
    tokenizer.no_padding()
    tokenizer.no_truncation()
    result = dict(energy=[],counts=[],order=[],docs=[],split="calibration",depth=args.depth)
    inputs = []
    for root in ("data","prose/data"):
        for line in (Path(root)/"calibration.jsonl").read_text("utf-8-sig").splitlines():
            doc = json.loads(line)
            assert doc["split"]=="calibration"
            ids = torch.tensor(tokenizer.encode(doc["text"],add_special_tokens=False).ids[:256])[None,:]
            inputs.append(ids)
            result["docs"].append(dict(id=doc["id"],domain=doc["domain"],tokens=ids.numel(),
                token_sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest()))
    assert len({r["id"] for r in result["docs"]})==len(inputs)
    states = [t.embed(ids).cpu() for ids in inputs]
    for i in range(args.depth):
        layer = t.layer(i)
        sums = torch.zeros(256,dtype=torch.float64)
        counts = torch.zeros(256,dtype=torch.long)
        def hook(module,a,o):
            energy,freq = reduce_energy(capture(module,a,o))
            sums.add_(energy)
            counts.add_(freq)
        handle = layer.mlp.experts.register_forward_hook(hook)
        for j,ids in enumerate(inputs):
            states[j] = t.step(layer,states[j].to(t.device),ids).cpu()
        handle.remove()
        assert counts.sum()==8*sum(ids.numel() for ids in inputs)
        result["energy"].append(sums.tolist())
        result["counts"].append(counts.tolist())
        result["order"].append(sums.argsort(descending=True,stable=True).tolist())
        print("layer",i,"energy",sums.sum().item(),flush=True)
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(result,allow_nan=False))
        del layer
    tmp.replace(args.output)


if __name__=="__main__":
    main()
