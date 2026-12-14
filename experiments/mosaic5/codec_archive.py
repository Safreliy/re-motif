"""Package frozen Mosaic inference binaries and replay the raw prediction files.

The paths in the index are relative to the input directory. Zip timestamps and
entry order are fixed. Only the raw MB51/MT51 lengths enter the primary budget.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import time
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import codec
import codec_controls
import data


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_map(archive, row):
    parts = [archive.read(row[k]+"."+k) for k in ("bank","task")]
    if [sha(x) for x in parts] != [row["bank"],row["task"]]:
        raise ValueError("corrupt inference archive")
    return parts


def rows(args):
    for path in sorted(args.raw.rglob("*.json")):
        if not path.with_suffix(".npz").is_file():
            continue
        meta = json.loads(path.read_bytes())
        if meta.get("method") not in args.methods or meta.get("split") != args.split:
            continue
        if args.k and meta["k"] != args.k:
            continue
        yield path, meta


def build(args):
    splits = json.loads(args.splits.read_bytes())["tasks"]
    archive = {}
    index = []
    for path, meta in rows(args):
        pt = path.with_suffix(".pt")
        if not pt.exists() and args.pt:
            pt = args.pt / pt.relative_to(args.raw)
        if sha(pt.read_bytes()) != meta["pt_sha"]:
            raise ValueError(pt)
        if sha(path.with_suffix(".npz").read_bytes()) != meta["npz_sha"]:
            raise ValueError(path)
        if codec_controls.legacy(meta["method"]):
            bank,task,budget=codec_controls.encode(pt,meta,splits[meta["task"]]["classes"])
        else:
            model = codec.from_checkpoint(pt)
            private_taps = meta.get("control") == "randomize"
            bank, task = codec.encode(model,private_taps=private_taps)
            restored = codec.decode(bank,task)
            assert codec.encode(restored,private_taps=private_taps) == (bank,task)
            assert model.hard_map() == restored.hard_map()
            torch.testing.assert_close(model.kernels(), restored.kernels(), rtol=0,atol=0)
            budget=codec.budget(bank,task)
        for key,raw in (("bank",bank),("task",task)):
            archive[sha(raw)+"."+key] = raw
        index.append(dict(raw=path.relative_to(args.raw).as_posix(), bank=sha(bank),
                          task=sha(task), meta=meta, budget=budget))
    if not index:
        raise ValueError("no matching checkpoints")
    archive["index.json"] = (json.dumps(index,sort_keys=True,separators=(",",":"))+"\n").encode()
    with NamedTemporaryFile(dir=args.archive.parent,delete=False) as f:
        temp=Path(f.name)
        with zipfile.ZipFile(f,"w") as out:
            for key,raw in sorted(archive.items()):
                info = zipfile.ZipInfo(key)
                info.create_system = 3
                out.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    temp.replace(args.archive)
    print("models",len(index),"entries",len(archive),flush=True)


@torch.no_grad()
def verify(args,inputs=None):
    results = []
    start_time = time.perf_counter()
    splits = json.loads(args.splits.read_bytes())["tasks"]
    if inputs is None:
        inputs = {}
    with zipfile.ZipFile(args.archive) as src:
        for row in json.loads(src.read("index.json")):
            meta = row["meta"]
            assert meta["split"] == args.split
            if args.replay_methods and meta["method"] not in args.replay_methods:
                continue
            if args.supports is not None and meta["support"] not in args.supports:
                continue
            path = (args.raw/row["raw"]).with_suffix(".npz")
            assert sha(path.read_bytes()) == meta["npz_sha"]
            spec = splits[meta["task"]]
            domain = spec["dataset"]
            if domain not in inputs:
                inputs[domain] = data.read(getattr(args,domain),domain)[0][
                    "test" if args.split=="test" else "train"]
            with np.load(path) as d:
                ids, y, ref, logits = (d[k] for k in ("example_id","y","pred","logits"))
            if args.split in ("validation","confirm"):
                assert spec["split"] == "validation"
                np.testing.assert_array_equal(ids,np.concatenate(spec["hold" if args.split=="validation" else "confirm"]))
            if codec_controls.legacy(meta["method"]):
                out=codec_controls.apply(*read_map(src,row),inputs[domain][ids],args.batch)
            else:
                model = codec.decode(*read_map(src,row))
                pred = []
                for start in range(0,len(ids),args.batch):
                    x = torch.from_numpy(inputs[domain][ids[start:start+args.batch]])
                    x = (x.float()-127.5)/127.5
                    if args.channels_last:
                        x = x.contiguous(memory_format=torch.channels_last)
                    pred.append(model(x).numpy())
                out = np.concatenate(pred)
            np.testing.assert_array_equal(ref,logits.argmax(1))
            assert meta["correct"] == int((ref==y).sum())
            if out.shape != logits.shape or not np.isfinite(out).all():
                raise ValueError(path)
            hard = out.argmax(1)
            err = np.flatnonzero(hard != ref)
            results.append(dict(raw=row["raw"], n=len(ids), correct=int((hard==y).sum()),
                max_abs=float(np.abs(out-logits).max()), changed=len(err),
                mismatch=[dict(id=int(ids[i]), truth=int(y[i]), cpu=int(hard[i]), gpu=int(ref[i]),
                    gap=float(logits[i,ref[i]]-logits[i,hard[i]])) for i in err]))
            if len(results)%20 == 0:
                print("replayed",len(results),flush=True)
    assert results
    report = dict(elapsed=time.perf_counter()-start_time,channels_last=args.channels_last,torch=str(torch.__version__), archive=sha(args.archive.read_bytes()),
        inputs=sum(r["n"] for r in results), changed=sum(r["changed"] for r in results),
        batch=args.batch, threads=args.threads, models=results)
    temp=args.verify.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2)+"\n")
    temp.replace(args.verify)
    print("predictions",report["inputs"],"changes",report["changed"])


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--pt",type=Path)
    p.add_argument("--verify",type=Path)
    p.add_argument("--replay-only",action="store_true")
    p.add_argument("--replay-methods",nargs="+")
    p.add_argument("--supports",type=int,nargs="+")
    p.add_argument("--channels-last",action="store_true")
    p.add_argument("--methods",nargs="+",default=["static","grow"])
    p.add_argument("--k",type=int)
    p.add_argument("--split",choices=["validation","confirm","test"],default="validation")
    p.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    p.add_argument("--c100",type=Path)
    p.add_argument("--c10",type=Path)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=128)
    return p


if __name__=="__main__":
    args = parser().parse_args()
    torch.set_num_threads(args.threads)
    if not args.replay_only:
        build(args)
    if args.verify:
        verify(args)
