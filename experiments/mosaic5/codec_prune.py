"""Experimental lossless pruning for a fixed bundle of maps, never used for selection."""
import numpy as np
import torch
import codec as c
from model import BASE, PORTS, DILATIONS, GROUPS


def mask_ids(bitmap):
    return [i for i in range(BASE) if bitmap & (1 << i)]


def tap_indices(bases):
    return [9*i+j for i in bases for j in PORTS[i]]


def encode(models):
    m = models[0]
    bank, _ = c.encode(m)
    assert next(iter(m.bank.state_dict())) == "taps"
    for other in models[1:]:
        c.check(c.encode(other)[0] == bank)
    ports = [port for d in m.defs for port in d]
    ids = [np.asarray(v.hard_map()["ids"]).reshape(-1) for v in models]
    keep = set(np.unique(np.concatenate(ids)).tolist())
    for i in reversed(range(len(ports))):
        if BASE+i in keep:
            keep.update(child for child, _, _ in ports[i])
    bases = sorted(i for i in keep if i < BASE)
    bitmap = sum(1 << i for i in bases)
    # In definitions, indices <16 are fixed primitive slots. New ports are dense.
    remap = {i:i for i in bases}
    defs = []
    i = BASE
    next_id = BASE
    for d in m.defs:
        new = []
        for port in d:
            if i in keep:
                new.append([[remap[child],binding,gain] for child,binding,gain in port])
                remap[i] = next_id
                next_id += 1
            i += 1
        if new:
            defs.append(new)
    encoded, _ = c.definitions(defs)
    old_size = len(c.definitions(m.defs)[0])
    weights = bank[c.BANK.size+old_size:]
    taps = np.frombuffer(weights[:BASE*9*4],dtype="<f4")
    shared = (b"MP51" + bank[4:7] + bytes([len(defs)]) + bitmap.to_bytes(2,"little")
              + encoded + taps[tap_indices(bases)].tobytes() + weights[BASE*9*4:])
    tasks = []
    # Tasks use a dense alphabet for both base and composite IDs.
    alphabet = sorted(keep)
    k = (len(alphabet)-1).bit_length()
    for model, arr in zip(models,ids):
        dense = np.searchsorted(alphabet,arr)
        raw = np.packbits((dense[:,None] >> np.arange(k-1,-1,-1)) & 1).tobytes()
        tasks.append(c.TASK.pack(b"MC51",model.head.out_features,c.digest(shared)) + raw + c.floats(model.head))
    return shared, tasks


def decode(bank, task):
    magic, width, flags, n = c.BANK.unpack_from(bank)
    tm, classes, sig = c.TASK.unpack_from(task)
    c.check(magic == b"MP51" and tm == b"MC51" and sig == c.digest(bank))
    bases = mask_ids(int.from_bytes(bank[8:10],"little"))
    defs, count, size = c.read_defs(bank[10:],n)
    indices = tap_indices(bases)
    taps = np.zeros(BASE*9,dtype="<f4")
    end = 10+size+4*len(indices)
    taps[indices] = np.frombuffer(bank[10+size:end],dtype="<f4")
    full = b"MB51"+bank[4:8]+bank[10:10+size]+taps.tobytes()+bank[end:]
    alphabet = np.array(bases+list(range(BASE,count)))
    k = (len(alphabet)-1).bit_length()
    num = len(DILATIONS)*width*GROUPS
    start = c.TASK.size
    stop = start+(num*k+7)//8
    raw = np.unpackbits(np.frombuffer(task[start:stop],dtype="u1"))
    ids = raw[:num*k].reshape(num,k) @ (1 << np.arange(k-1,-1,-1))
    unpacked = alphabet[ids]
    shifts = np.arange((count-1).bit_length()-1,-1,-1)
    data = np.packbits((unpacked[:,None] >> shifts) & 1).tobytes()
    private = c.TASK.pack(b"MT51",classes,c.digest(full)) + data + task[stop:]
    return c.decode(full,private)


@torch.no_grad()
def synthetic():
    from growth import mutate
    torch.manual_seed(123)
    m = c.Mosaic(width=16,growth=True).eval()
    m.set_defs([mutate(0,1,1,2),mutate(2,3,2,1),mutate(17,5,3,2)])
    x = torch.randn(7,3,32,32)
    result = []
    for selected in ([5],[19],[5,19],[5,19,20]):
        m.routes.zero_()
        for i,j in enumerate(selected):
            m.routes[:,i::len(selected),:,j] = 1
        b, (t,) = encode([m])
        restored = decode(b,t)
        assert torch.equal(m(x),restored(x))
        assert encode([restored]) == (b,[t])
        result.append(dict(ids=selected, defs=restored.defs, bits=8*(len(b)+len(t))))
    return result


@torch.no_grad()
def evaluate(args):
    import json
    import data
    import zlib
    train = data.read(args.c100,"c100")[0]["train"]
    splits = json.loads(args.splits.read_text())["tasks"]
    report = dict(synthetic=synthetic(), methods={})
    for method in args.methods:
        paths = [args.raw/f"{method}_{task}_100_0_0.pt" for task in ("c10","c11")]
        models = [c.from_checkpoint(p) for p in paths]
        bank, tasks = encode(models)
        bases = mask_ids(int.from_bytes(bank[8:10],"little"))
        row = dict(bank=8*len(bank), tasks=[], bases=bases, taps=len(tap_indices(bases)),
                   zlib_bank=8*len(zlib.compress(bank,9)))
        for path, m, task in zip(paths,models,tasks):
            meta = json.loads(path.with_suffix(".json").read_text())
            assert meta["split"] == "validation"
            assert c.hashlib.sha256(path.read_bytes()).hexdigest() == meta["pt_sha"]
            raw = np.load(path.with_suffix(".npz"))
            ids = np.concatenate(splits[meta["task"]]["hold"])
            np.testing.assert_array_equal(raw["example_id"],ids)
            x = (torch.from_numpy(train[ids]).float()-127.5)/127.5
            original = c.encode(m)
            restored = c.decode(*original)
            tiny = decode(bank,task)
            def infer(model):
                return torch.cat([model(z) for z in x.split(128)])
            y = infer(m)
            regular = infer(restored)
            compact = infer(tiny)
            assert torch.equal(y,regular)
            assert torch.equal(y,compact)
            np.testing.assert_array_equal(y.argmax(1).numpy(),raw["pred"])
            row["tasks"].append(dict(id=path.stem, sha256=meta["pt_sha"], n=len(x),
                cpu_max_abs=float((y-compact).abs().max()), gpu_label_diff=0,
                full=c.budget(*original), ports_before=len(m.expansion),ports_after=len(tiny.expansion),
                task=8*len(task),zlib_task=8*len(zlib.compress(task,9)),
                total={str(i):8*(len(task)+len(bank)/i) for i in (1,16,100)}))
        report["methods"][method] = row
        print(method, row["tasks"][0])
    args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    parser = ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--c100",type=Path,required=True)
    parser.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    parser.add_argument("--methods",nargs="+",default=["static","grow"])
    torch.set_num_threads(2)
    evaluate(parser.parse_args())
