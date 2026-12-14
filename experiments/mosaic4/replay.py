"""Run an exported NM4 task on full RGB with no trainer or search state."""
import argparse
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import export, export_graph
else:
    import export, export_graph


def normalize(x):
    if x.dtype != np.uint8 or x.ndim != 4 or tuple(x.shape[1:]) != (3,32,32):
        raise ValueError("Expected uint8 NCHW RGB 32×32")
    return (x.astype(np.float32)-127.5)/127.5


def scalar(trace, w, x):
    """Direct edge sums with no scatter, batching or remapping of graph nodes."""
    y = x.reshape(-1,3,8,4,8,4).transpose(0,2,4,1,3,5).reshape(-1,48)
    ports = list(y.T.copy())
    for row in trace["rows"]:
        a = w[row["addr"]]
        z = np.zeros(len(y), dtype=w.dtype)
        for j,i in enumerate(row["inputs"]):
            z += ports[i]*a[j]
        z += a[-1]
        act = row["act"]
        if act == "relu":
            np.maximum(z,0,out=z)
        elif act == "tanh":
            np.tanh(z,out=z)
        elif act == "silu":
            z /= 1+np.exp(-z)
        elif act != "id":
            raise ValueError(act)
        ports.append(z)
    out = np.stack([ports[i] for i in trace["outputs"]], axis=1)
    return out.reshape(len(x),2,4,2,4,-1).mean(axis=(2,4)).reshape(len(x),-1)


def prepare(model):
    kind = model["kind"]
    if kind == "dag1":
        trace = export_graph.expand(model["lib"], model["map"], model["w"])
        info = export_graph.profile(trace,model["head"])
        def features(x):
            return scalar(trace,model["w"],x)
    elif kind == "head_only":
        info = dict(mac=192*len(model["classes"]))
        def features(x):
            return x.reshape(-1,3,8,4,8,4).mean((3,5)).reshape(-1,192)
    elif kind == "linear_q4":
        w = export.unpack4(model["q4"], len(model["classes"]))*model["scale"]
        return lambda x: x.reshape(len(x),-1)@w+model["bias"], dict(mac=w.size)
    elif kind == "cnn":
        import torch
        if __package__:
            from .controls import cnn
        else:
            from controls import cnn
        network = cnn(len(model["classes"])).eval()
        network.load_state_dict({k:torch.from_numpy(v) for k,v in model["weights"].items()})
        @torch.inference_mode()
        def classify(x):
            return network(torch.from_numpy(x)).numpy()
        cost = 0
        size = 32
        for module in network.modules():
            if isinstance(module,torch.nn.Conv2d):
                cost += module.weight.numel()*size**2
            elif isinstance(module,torch.nn.MaxPool2d):
                size //= module.stride
            elif isinstance(module,torch.nn.Linear):
                cost += module.weight.numel()
        return classify, dict(mac=cost)
    else:
        raise ValueError(kind)
    head = model["head"]
    return lambda x: features(x)@head[:-1]+head[-1], info


def infer(model, rgb, batch=128):
    compute, _ = prepare(model)
    scores = np.concatenate([compute(normalize(rgb[i:i+batch])) for i in range(0,len(rgb),batch)])
    if scores.shape != (len(rgb),len(model["classes"])) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    return np.asarray(model["classes"])[scores.argmax(1)], scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",type=Path)
    parser.add_argument("image",type=Path,help="32×32 RGB image or NCHW uint8 .npy")
    args = parser.parse_args()
    model = export.load(args.task)
    if args.image.suffix == ".npy":
        rgb = np.load(args.image, allow_pickle=False)
    else:
        from PIL import Image
        with Image.open(args.image) as im:
            rgb = np.asarray(im.convert("RGB")).transpose(2,0,1)[None]
    ids, scores = infer(model,rgb)
    print(json.dumps(dict(classes=model["classes"],predicted=ids.tolist(),scores=scores.tolist()),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
