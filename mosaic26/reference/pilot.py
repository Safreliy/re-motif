"""Small routed Olala microdistillation contingency for A."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn


MODES = ("private64", "shared220r8", "shared252")
EXTRA_CONTROLS = ("private146", "private158", "private252")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


class Expert(nn.Module):
    def __init__(self, size, width):
        super().__init__()
        self.up = nn.Linear(size, width, bias=False)
        self.down = nn.Linear(width, size, bias=False)

    def forward(self, x):
        return self.down(self.up(x).relu().square())


class RoutedBank(nn.Module):
    def __init__(self, mode, size=384, consumers=4):
        super().__init__()
        self.mode = mode
        self.consumers = consumers
        if mode.startswith("private"):
            width = int(mode.removeprefix("private"))
            self.private = nn.ModuleList(Expert(size, width) for _ in range(consumers))
        else:
            width = 220 if mode == "shared220r8" else 252
            self.up = nn.Linear(size, width, bias=False)
            self.down = nn.Linear(width, size, bias=False)
            self.links = nn.Parameter(torch.ones(consumers, width) + .1 * torch.randn(consumers, width))
        if mode == "shared220r8":
            self.residual = nn.ModuleList(Expert(size, 8) for _ in range(consumers))

    def forward(self, x, consumer):
        if self.mode.startswith("private"):
            return self.private[consumer](x)
        output = self.down(self.up(x).relu().square() * self.links[consumer])
        if self.mode == "shared220r8":
            output = output + self.residual[consumer](x)
        return output

    def all(self, x, disable=None):
        if self.mode.startswith("private"):
            return torch.stack([network(x) for network in self.private], dim=1)
        if disable == "bank":
            result = x.new_zeros(len(x), self.consumers, x.shape[-1])
        else:
            h = self.up(x).relu().square()
            result = self.down(h[:, None] * self.links[None, :])
        if self.mode == "shared220r8" and disable != "residual":
            result = result + torch.stack([network(x) for network in self.residual], dim=1)
        return result


def pack(capture, ids, mask):
    matched = (capture["ids"][mask, :, None] == ids[None, None, :])
    token, route, expert = torch.where(matched)
    source = capture["expert_y"][mask]
    gates = torch.zeros((len(source), len(ids)), dtype=capture["route"].dtype)
    outputs = torch.zeros((len(source), len(ids), source.shape[-1]), dtype=source.dtype)
    gates[token, expert] = capture["route"][mask][token, route]
    outputs[token, expert] = source[token, route]
    active = (gates != 0).any(1)
    return {"x": capture["x"][mask][active].contiguous(), "y": outputs[active].contiguous(),
            "gate": gates[active].contiguous(), "doc_id": capture["doc_id"][mask][active].contiguous(),
            "ids": ids}


def prepare(train, development, out):
    out.mkdir(parents=True, exist_ok=True)
    fit_source = torch.load(train, weights_only=True, mmap=True)
    cal_source = torch.load(development, weights_only=True, mmap=True)
    fit_docs = torch.arange(4, 9)
    fit_mask = torch.isin(fit_source["doc_id"], fit_docs)
    cal_mask = ~torch.isin(cal_source["doc_id"], fit_docs)
    assignments = fit_source["ids"][fit_mask][fit_source["route"][fit_mask] != 0].reshape(-1).long()
    ids = assignments.bincount().argsort(descending=True, stable=True)[:4]
    manifest = {}
    for split, source, mask in (("fit", fit_source, fit_mask), ("cal", cal_source, cal_mask)):
        data = pack(source, ids, mask)
        if not len(data["x"]):
            raise ValueError(f"No active examples in {split}")
        file = out / (split + ".pt")
        torch.save(data, file)
        manifest[split] = {"file": file.name, "sha256": digest(file), "tokens": len(data["x"]),
                           "documents": data["doc_id"].unique().tolist(), "ids": ids.tolist(),
                           "routes": int((data["gate"] != 0).sum())}
    manifest["source_sha256"] = {"fit": digest(train), "cal": digest(development)}
    write_json(out / "inputs.json", manifest)
    print(json.dumps(manifest), flush=True)


def ratios(prediction, teacher, gate, eps=1e-20):
    error = prediction - teacher
    mask = (gate != 0).to(error.dtype)
    indiv_sse = (error.square().sum(-1) * mask).sum()
    indiv_energy = (teacher.square().sum(-1) * mask).sum()
    mix = (error * gate[..., None]).sum(1)
    target = (teacher * gate[..., None]).sum(1)
    return indiv_sse / indiv_energy.clamp_min(eps), mix.square().sum() / target.square().sum().clamp_min(eps)


def scores(model, data, disable=None):
    with torch.inference_mode():
        x, y, gate = data["x"], data["y"], data["gate"]
        estimate = torch.cat([model.all(rows, disable) for rows in x.split(256)])
        indiv, mix = ratios(estimate, y, gate)
    return {"expert_nmse": float(indiv), "mix_nmse": float(mix)}


def fit(args):
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    inputs = json.loads((args.data / "inputs.json").read_text())
    tensors = {}
    for split in ("fit", "cal"):
        source = args.data / inputs[split]["file"]
        if digest(source) != inputs[split]["sha256"]:
            raise ValueError(f"Capture checksum differs: {split}")
        session = torch.load(source, weights_only=True, mmap=True)
        tensors[split] = {key: session[key].float().to(device) for key in ("x", "y", "gate")}
    receipts = {}
    fit_data = tensors["fit"]
    for seed in args.seeds:
        for mode in args.modes:
            torch.manual_seed(seed)
            generator = torch.Generator(device=device).manual_seed(seed)
            model = RoutedBank(mode).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            trace = []
            received = time.perf_counter()
            for step in range(args.steps + 1):
                if not step % 8 or step == args.steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    line = {"step": step, "elapsed_seconds": time.perf_counter() - received,
                            **{name: scores(model, data) for name, data in tensors.items()}}
                    trace.append(line)
                    print(seed, mode, line, flush=True)
                if step == args.steps:
                    break
                idx = torch.randint(len(fit_data["x"]), (args.batch,), generator=generator, device=device)
                pred = model.all(fit_data["x"][idx])
                expert, mix = ratios(pred, fit_data["y"][idx], fit_data["gate"][idx])
                loss = (expert + mix) * .5
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            key = f"{mode}-{seed}"
            saved = args.out / (key + ".pt")
            checkpoint = {"mode": mode, "seed": seed, "layer": 0, "params": model.state_dict(),
                          "ids": inputs["fit"]["ids"]}
            torch.save(checkpoint, saved)
            restored = RoutedBank(mode).to(device)
            restored.load_state_dict(torch.load(saved, weights_only=True)["params"])
            assert scores(restored, tensors["cal"]) == trace[-1]["cal"]
            ablated = {what: scores(restored, tensors["cal"], what) for what in ("bank", "residual")
                       if not mode.startswith("private")}
            receipts[key] = {"trace": trace, "checkpoint_sha256": digest(saved), "disk_bytes": saved.stat().st_size,
                             "parameters": sum(p.numel() for p in model.parameters()), "ablation_cal": ablated,
                             "elapsed_seconds": time.perf_counter() - received}
            write_json(args.out / "results.json", {"inputs": inputs, "results": receipts, "device": str(device)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    packing = command.add_parser("prepare")
    packing.add_argument("--train", type=Path, required=True)
    packing.add_argument("--development", type=Path, required=True)
    packing.add_argument("--out", type=Path, required=True)
    training = command.add_parser("fit")
    training.add_argument("--data", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--device", default="cpu")
    training.add_argument("--steps", type=int, default=64)
    training.add_argument("--batch", type=int, default=128)
    training.add_argument("--seeds", nargs="+", type=int, default=[25])
    training.add_argument("--modes", nargs="+", choices=(*MODES, *EXTRA_CONTROLS), default=MODES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.command == "prepare":
        prepare(args.train, args.development, args.out)
    else:
        fit(args)


if __name__ == "__main__":
    main()
