"""Pack actual domain files and evaluate the reopened maps on dev only."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from .__main__ import load_model, sha, encode, sync, save_json
from .codec import encode_map, decode_map
from .maps import apply_map, restore_model
from .pairs import read


def pack(path,out,bits,block):
    base = torch.load(path,weights_only=True,map_location="cpu")
    start = time.perf_counter()
    item = encode_map(base,bits,block)
    torch.save(item,out,_use_new_zipfile_serialization=False)
    seconds = time.perf_counter()-start
    packed = torch.load(out,weights_only=True,map_location="cpu")
    start = time.perf_counter()
    tensors = decode_map(packed)
    decode_seconds = time.perf_counter()-start
    n,sq = 0,0.
    for i,layer in base["layers"].items():
        for k,v in layer.items():
            actual = tensors["layers"][i][k]
            if v.is_floating_point():
                n += v.numel()
                sq += float((v.float()-actual.float()).square().sum())
            elif not torch.equal(actual,v):
                raise ValueError("address metadata changed")
    return dict(bytes=out.stat().st_size,sha256=sha(out),path=str(out),bits=bits,
                block=block,encode_seconds=seconds,decode_seconds=decode_seconds,
                coefficient_rmse=(sq/n)**.5,coefficient_count=n,
                packed_data_bytes=packed["codec"]["data"].numel(),
                block_scale_bytes=2*packed["codec"]["amax"].numel())


def main(args):
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    info = dict(args=vars(args),runs={},inputs={},
                code={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")})
    if args.evaluate:
        from mosaic8.search.evaluate import evaluate
        model = load_model(args.model,args.device)
        tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    sets = {}
    for key in args.variants:
        for seed in args.seeds:
            path = Path(f"{key}.{seed}.pt")
            base = torch.load(path,weights_only=True,map_location="cpu")
            domain = base["domain"]
            folder = out/path.parent.name
            folder.mkdir(parents=True,exist_ok=True)
            if args.evaluate and domain not in sets:
                source = Path(args.data)/domain
                docs,queries = source/"docs.jsonl",source/"dev.jsonl"
                index = Path(args.cache)/domain/"docs.npy"
                sets[domain] = read(docs), read(queries), np.load(index)
                info["inputs"][domain] = {str(f):sha(f) for f in (index,docs,queries)}
            records = []
            for bits in [16,*args.bits]:
                if bits==16:
                    entry = dict(path=str(path),bits=bits,bytes=path.stat().st_size,sha256=sha(path))
                else:
                    entry = pack(path,folder/f"{path.stem}.q{bits}.pt",bits,args.block)
                if args.evaluate:
                    docs,dev,index = sets[domain]
                    start = sync()
                    apply_map(model,entry["path"])
                    entry["apply_seconds"] = sync()-start
                    q = encode(model,tok,dev)
                    restore_model(model)
                    ranks = folder/f"{path.stem}.q{bits}.dev.jsonl"
                    entry["dev"] = evaluate(docs,dev,index,q,ranks)
                    entry["ranks_sha256"] = sha(ranks)
                print(path,bits,entry["bytes"],entry.get("dev"),flush=True)
                records.append(entry)
            info["runs"][path.as_posix()] = records
            save_json(out/"pack.json",info)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants",nargs="+",required=True,help="paths without .SEED.pt")
    p.add_argument("--out",required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=[81,82,83])
    p.add_argument("--bits",nargs="+",type=int,choices=[2,4,8],default=[8,4,2])
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--block",default=64,type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--cache",default="cache")
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--data",default="data")
    main(p.parse_args())
