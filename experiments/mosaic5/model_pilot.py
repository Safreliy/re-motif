"""Compact pilot records for offline hard-map and availability audits.

Only validation. Preserve final heads, discrete choices and support of the
route search. The one-hot replacement logits do not resume optimization.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from model import Mosaic


BUNDLE = Path(__file__).with_name("model_pilot.npz")
PLANS = ("a16", "a17", "a20", "a25", "a27")


def original(path, meta):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["pt_sha"]
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.no_grad()
def unpack(path, meta, records):
    raw = records[meta["pt_sha"]]
    assert path.parent.name in PLANS and meta["split"] == "validation"
    source = path.parent.parent / meta["source"]
    assert source.parent.parent.resolve() == path.parent.parent.resolve()
    src = original(source, json.loads(source.with_suffix(".json").read_bytes()))
    source_net = Mosaic(**src["config"]).set_map(src["hard"])
    source_net.load_state_dict(src["state"])
    assert source_net.hard_map() == src["hard"]
    m = source_net.transfer(5)
    base = m.hard_map()
    if meta.get("probe"):
        # Reuse the measured perturbed matrix once per source. Replaying
        # the same noise across PyTorch versions need not be bit-exact.
        perturbed = torch.from_numpy(records["probe_" + source.stem])
        delta = (perturbed - m.bank.mix).abs().max().item()
        assert 0 < delta < 1.1e-6
        m.bank.mix.copy_(perturbed)
    size = m.routes[..., 0].numel()
    ids = torch.from_numpy(raw[:size].copy()).long().reshape(m.routes.shape[:-1])
    tail = size + m.routes.numel() // 8
    allowed = np.unpackbits(raw[size:tail]).astype(bool).reshape(m.routes.shape)
    m.routes.zero_().masked_fill_(~torch.from_numpy(allowed), -10000.)
    m.routes.scatter_(-1, ids.unsqueeze(-1), 1.)
    head = torch.from_numpy(raw[tail:].copy().view("<f4"))
    weight, bias = m.head.weight, m.head.bias
    weight.copy_(head[:-len(bias)].reshape_as(weight))
    bias.copy_(head[-len(bias):])
    hard = m.hard_map()
    assert hashlib.sha256(json.dumps(hard, sort_keys=True).encode()).hexdigest() == meta["map_sha"]
    return dict(config=dict(src["config"], tasks=1, classes=5), state=m.state_dict(), hard=hard, base=base)


def load_transfer(path):
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if path.exists():
        return original(path, meta)
    with np.load(BUNDLE, allow_pickle=False) as f:
        return unpack(path, meta, f)


def build(root):
    records = {}
    for plan in PLANS:
        for path in sorted((root / plan).glob("*.json")):
            if not path.with_suffix(".npz").exists():
                continue
            meta = json.loads(path.read_bytes())
            d = original(path.with_suffix(".pt"), meta)
            state = d["state"]
            ids = np.asarray(d["hard"]["ids"], dtype=np.uint8).flatten()
            mask = np.packbits((state["routes"] > -100).numpy())
            head = torch.cat([state[k].flatten() for k in ("head.weight", "head.bias")])
            raw = np.concatenate([ids, mask, head.numpy().astype("<f4").view(np.uint8)])
            records[meta["pt_sha"]] = raw
            if meta.get("probe"):
                key = "probe_" + Path(meta["source"]).stem
                records.setdefault(key, state["bank.mix"].numpy())
            check = unpack(path.with_suffix(".pt"), meta, records)
            assert check["hard"] == d["hard"] and check["base"] == d["base"], path
            for k, v in state.items():
                decoded = check["state"][k]
                if k == "routes":
                    assert torch.equal(v > -100, decoded > -100)
                else:
                    assert torch.equal(v, decoded), (path, k)
    assert len(records) == 504 + 6
    return records


if __name__ == "__main__":
    torch.set_num_threads(1)
    np.savez_compressed(sys.argv[2], **build(Path(sys.argv[1])))
