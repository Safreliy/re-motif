"""Spatial acceptance checks on frozen routes, in eval mode."""
import random
import torch
from relations import relations, score


def orders():
    rng = random.Random(4021)
    within = sum([rng.sample(range(i, i+16), 16) for i in range(0,64,16)], [])
    across = rng.sample(range(64), 64)
    return dict(within=within, across=across)


def permute(x, order):
    # Flatten axes in quadrant-major order, as in mosaic4/report_invariance.py
    axes = (0,1,2,5,3,6,4,7)
    shape = (len(x),3,2,4,4,2,4,4)
    tiles = x.reshape(shape).permute(axes).reshape(len(x),3,64,4,4)
    return tiles[:,:,order].reshape(len(x),3,2,2,4,4,4,4).permute(
        0,1,2,4,6,3,5,7).reshape_as(x)


@torch.no_grad()
def decisions(m, x, y, batch=128):
    """Use symmetric RGB normalization for exact reproduction of IV transforms."""
    m.eval()
    output = {}
    assert torch.equal(permute(x, list(range(64))), x)
    for mode,z in (("base",x), ("within",permute(x,orders()["within"])),
                   ("across",permute(x,orders()["across"])),
                   ("rb",x.flip(1)), ("gray",x.mean(1,keepdim=True).expand_as(x))):
        logits = torch.cat([m(a, hard=True) for a in z.split(batch)])
        pred = logits.argmax(1)
        if mode == "base":
            baseline = pred
            raw = logits
        output[mode] = dict(n=len(x), correct=int((pred == y).sum()),
            changed=int((pred != baseline).sum()), max_abs=float((raw-logits).abs().max()),
            pred=pred.tolist())
    return output


def witness(m, x, patches=True):
    """Intervene on two patches (or entire quadrants), record one pre-pool node."""
    m.eval()
    side = 4 if patches else 16
    a = (..., slice(16-side,16), slice(16-side,16))
    b = (..., slice(16,16+side), slice(16,16+side))
    images = x[:1].detach().repeat(4,1,1,1)
    images[1::2][a] = 0
    images[2:][b] = 0
    images.requires_grad_(True)
    logits, levels = m(images, hard=True, trace=True)
    result = {}
    for name, level in levels.items():
        if level.ndim != 4 or level.shape[-2:] not in ((8,8),(16,16)):
            continue
        detached = level.detach()
        delta = detached[0]-detached[1]-detached[2]+detached[3]
        index = tuple(map(int, torch.unravel_index(delta.abs().argmax(), delta.shape)))
        node = level[(0, *index)]
        g, = torch.autograd.grad(node, images, retain_graph=True)
        assert g[1:].abs().max() == 0, "Batch coupling during evaluation"
        g = g[0]
        patch = g.reshape(3,8,4,8,4).abs().sum((0,2,4))
        vals = detached[(slice(None), *index)]
        result[name] = dict(node=index, f=vals.tolist(), delta_a=float(vals[0]-vals[1]),
            delta_b=float(vals[0]-vals[2]), mixed=float(delta[index]),
            gradient_a=float(g[a].norm()), gradient_b=float(g[b].norm()),
            input_nonzero=int(g.count_nonzero()), patch_nonzero=int(patch.count_nonzero()),
            patch_l1=patch.tolist())
    assert result
    return dict(side=side, levels=result, logits=logits.detach().tolist())


@torch.no_grad()
def probe(m, batch=128, strength=0.001, groups=("train","both"), hard=True):
    """Ridge probe after symmetric pooling at each level; fit only on train quartets."""
    m.eval()
    device = next(m.parameters()).device
    out = {}
    weights = {}
    for name, (x,y,_) in relations().items():
        if name not in groups:
            continue
        features = {}
        for z in torch.from_numpy(x).split(batch):
            _, levels = m(z.to(device), hard=hard, trace=True)
            for key,f in levels.items():
                if f.ndim == 4:
                    f = torch.nn.functional.adaptive_avg_pool2d(f, 2)
                features.setdefault(key, []).append(f.flatten(1).cpu().double())
        out[name] = {}
        for key, parts in features.items():
            f = torch.cat(parts)
            if name == "train":
                mu = f.mean(0)
                sd = f.std(0).clamp_min(1e-5)
                u = (f-mu)/sd
                t = torch.from_numpy(2.*y-1)
                mat = u.T@u
                mat.diagonal().add_(strength*len(y))
                w = torch.linalg.solve(mat, u.T@t)
                weights[key] = mu, sd, w
            mu, sd, w = weights[key]
            z = ((f-mu)/sd)@w
            out[name][key] = dict(score(y,torch.stack((-z,z),1).numpy()),
                                  rms=float(z.square().mean().sqrt()))
    return out


@torch.no_grad()
def reachable(m, name, node):
    """Reverse boolean propagation through nonzero compiled edges and residuals."""
    from model import DILATIONS
    from torch.nn.functional import conv_transpose2d
    pyramid = getattr(m,"pyramid",False)
    side = 16 if pyramid and name in ("patch","level0","level1") else 8
    mask = m.routes.new_zeros(1,m.width,side,side)
    mask[(0,*node)] = 1
    kernels = m.kernels(True)
    depth = {"patch":0, "pool":2}.get(name)
    if depth is None:
        depth = int(name[5:])+1
    for i in reversed(range(depth)):
        early = pyramid and i < 2
        if early and mask.shape[-1]==8:
            mask = mask.repeat_interleave(2,-2).repeat_interleave(2,-1)
        d = DILATIONS[i]
        active = mask * (m.bank.norm[i].weight != 0)[None,:,None,None]
        edges = (kernels[i] != 0).float()
        if early and not m.spatial:
            # Each original 4x4 patch is an independent two-by-two tile.
            blocks = active.reshape(1,m.width,8,2,8,2).permute(0,2,4,1,3,5)
            z = conv_transpose2d(blocks.reshape(64,m.width,2,2),edges,padding=d,dilation=d)
            z = z.reshape(1,8,8,m.width,2,2).permute(0,3,1,4,2,5).reshape_as(mask)
        else:
            z = conv_transpose2d(active,edges,padding=d if m.spatial else 0,dilation=d)
        mask = (mask + z > 0).float()
    p = m.bank.patch
    mask *= (p[1].weight != 0)[None,:,None,None]
    pixels = conv_transpose2d(mask,(p[0].weight != 0).float(),stride=p[0].stride) > 0
    return int(pixels.sum())


def run(args):
    import data
    import json
    import numpy as np
    import hashlib
    from model import Mosaic
    torch.set_num_threads(args.threads)
    torch.manual_seed(34)
    obj = torch.load(args.pt, map_location="cpu", weights_only=True)
    m = Mosaic(**obj["config"]).set_map(obj["hard"])
    m.load_state_dict(obj["state"])
    assert m.hard_map() == dict({"skip":False,"unit":False}, **obj["hard"])
    m.eval()
    spec = json.loads(args.splits.read_text())["tasks"][args.task]
    assert spec["split"] == "validation"
    ids = np.concatenate(spec["hold"])
    imgs, labels = data.read(args.c100,"c100")
    y = torch.tensor([spec["classes"].index(int(v)) for v in labels[ids,1]])
    x = (torch.from_numpy(imgs["train"][ids]).float()-127.5)/127.5
    record = dict(task=args.task, ids=ids.tolist(), y=y.tolist(), config=obj["config"],
                  sha256=hashlib.sha256(args.pt.read_bytes()).hexdigest(),
                  torch=torch.__version__, orders=orders())
    with torch.no_grad():
        soft = torch.cat([m(z,hard=False) for z in x.split(128)]).argmax(1)
        record["soft"] = dict(correct=int((soft == y).sum()), pred=soft.tolist())
    record["decisions"] = decisions(m,x,y)
    for key in ("patches","quadrants"):
        record[key] = witness(m,x,key=="patches")
        for name, entry in record[key]["levels"].items():
            entry["reachable"] = reachable(m,name,entry["node"])
            assert entry["input_nonzero"] <= entry["reachable"]
    for hard in (True, False):
        record["relation_hard" if hard else "relation_soft"] = probe(m, hard=hard,
            groups=("train","colors","position","both"))
        if hard and getattr(args, "hard_checkpoint", None):
            temp = args.hard_checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
            temp.replace(args.hard_checkpoint)
    args.output.write_text(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
    print(args.pt.name, record["patches"]["levels"]["level5"]["mixed"],
          [(k,v["correct"],v["changed"]) for k,v in record["decisions"].items()],
          record["relation_hard"]["both"]["readout"])


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("pt",type=Path)
    parser.add_argument("task",choices=("c10","c11"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--c100",type=Path,required=True)
    parser.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--hard-checkpoint",type=Path)
    run(parser.parse_args())
