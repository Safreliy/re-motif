"""Replay NM4 models from a directory of per-run JSON files."""
import argparse
import csv
import json
from io import BytesIO
from contextlib import nullcontext
from zipfile import ZipFile
from pathlib import Path
import zlib

import numpy as np
import torch
import codec
import data
import export
import replay

KEYS = ("method","task","k","seed","support")


def raw_size(buf):
    return len(codec.MAGIC)+len(zlib.decompress(buf[len(codec.MAGIC):])) if buf else 0


def record(meta, checkpoint, classes, rgb, labels, output, *, perturb=False, keep=False):
    pair = export.encode(checkpoint,meta["method"],classes)
    model = export.decode(*pair)
    _, info = replay.prepare(model)
    scores = replay.infer(model,rgb)[1]
    pred = scores.argmax(1)
    ref = np.asarray(meta["pred"])
    if not (len(ref) == len(rgb) == meta["n"] and ref.shape == pred.shape == labels.shape
            and int((ref == labels).sum()) == meta["correct"]):
        raise ValueError("Reference order or labels mismatch")
    diff = np.flatnonzero(pred != ref)
    row = {k:meta[k] for k in KEYS}
    row.update(shared_bytes=len(pair[0]),task_bytes=len(pair[1]),
               shared_raw=raw_size(pair[0]),task_raw=raw_size(pair[1]),
               n=len(pred),correct=int((pred == labels).sum()),disagree=len(diff),
               shared_sha=export.sha(pair[0]) if pair[0] else "",task_sha=export.sha(pair[1]),
               mac=info["mac"],live_mac=info.get("live_mac",info["mac"]))
    result = dict(**row,info=info,reference_correct=meta["correct"],different=diff.tolist(),
                  predictions_sha256=export.sha(pred.astype("u1").tobytes()))
    if meta["method"]=="iii_exact":
        import export_iii
        native = export_iii.native(model)
        decoded = export.decode(*native)
        if codec.pack(decoded)!=codec.pack(model):
            raise ValueError("III native stream differs from deployed IR")
        result["native"] = dict(shared_bytes=len(native[0]), task_bytes=len(native[1]),
                                shared_raw=raw_size(native[0]),task_raw=raw_size(native[1]),
                                shared_sha=export.sha(native[0]),task_sha=export.sha(native[1]))
        if keep:
            result["native"]["paths"]=export.save(output/"native",native)
    if keep:
        result["paths"] = export.save(output/"models",pair)
    if perturb:
        gray = np.rint(rgb.mean(axis=1,keepdims=True)).astype("u1")
        for name,x in [("bgr",rgb[:,::-1]),("gray",np.repeat(gray,3,axis=1))]:
            y = replay.infer(model,x)[1].argmax(1)
            result[name] = dict(correct=int((y == labels).sum()),changed=int((y != pred).sum()))
    return row, result


def records(args):
    if args.ledger:
        for ledger in args.ledger:
            with ledger.open() as src:
                for line in src:
                    if line.strip():
                        yield json.loads(line)
    else:
        for path in sorted(args.raw.rglob("*.json")):
            yield json.loads(path.read_text())


def checkpoint_bytes(source, key):
    if isinstance(source, ZipFile):
        if key not in source.NameToInfo:
            matches = [n for n in source.namelist() if n.endswith("/"+key) or n==Path(key).name]
            if len(matches)!=1:
                raise ValueError(f"Ambiguous or missing checkpoint {key}")
            key = matches[0]
        return source.read(key)
    return (source/key).read_bytes()


def run(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=True)
    tasks = json.loads(args.manifest.read_text())["tasks"]
    test = json.loads(args.test.read_text()) if args.test else None
    split = "test" if test else "validation"
    arrays, seen, shared = {}, set(), {}
    context = ZipFile(args.raw) if args.raw.is_file() else nullcontext(args.raw)
    with context as source, (args.out/"replay.jsonl").open("w") as log, (args.out/"cost.csv").open("w",newline="") as f:
        for meta in records(args):
            if not isinstance(meta,dict) or meta.get("split") != split or "pred" not in meta:
                continue
            key = tuple(meta[k] for k in KEYS)
            if key in seen:
                raise ValueError(f"Duplicate record {key}")
            spec = tasks[meta["task"]]
            groups = test[meta["task"]] if test else spec["hold"]
            indices = [i for group in groups for i in group]
            labels = np.repeat(np.arange(len(groups)),list(map(len,groups)))
            name = spec["dataset"]
            if name not in arrays:
                arrays[name] = data.read(getattr(args,name),name)[0]["test" if test else "train"]
            model_data = checkpoint_bytes(source,meta["checkpoint"])
            if export.sha(model_data) != meta["sha256"]:
                raise ValueError(f"Checkpoint digest mismatch {key}")
            checkpoint = torch.load(BytesIO(model_data),weights_only=True,map_location="cpu")
            example = key[2:] == (100,0,0)
            row, detail = record(meta,checkpoint,spec["classes"],arrays[name][indices],labels,args.out,
                                 perturb=example,keep=example or args.keep_all)
            library_key = (meta["method"],meta["seed"])
            sha = row["shared_sha"]
            if sha != shared.setdefault(library_key,sha):
                raise ValueError(f"Library changed on {key} within method and seed")
            detail["checkpoint_sha256"] = meta["sha256"]
            if not seen:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log.write(json.dumps(detail,separators=(",",":"))+"\n")
            seen.add(key)
            if len(seen)%100 == 0:
                log.flush()
                f.flush()
                print(f"{len(seen)} {split} checks done",flush=True)
    if not seen:
        raise ValueError("No records")
    print(f"{split}, {len(seen)} records")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--ledger",type=Path,nargs="+",help="explicit input JSONL logs")
    p.add_argument("--manifest",type=Path,default=Path("docs/mosaic4/manifest.json"))
    p.add_argument("--test",type=Path,help="class-major test.json after freeze only")
    p.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    p.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--keep-all",action="store_true")
    run(p.parse_args())
