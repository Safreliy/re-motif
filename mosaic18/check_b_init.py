"""Verify identity vs gate in the full CPU initialization path."""
import hashlib
import torch
from mosaic18.train import build_model


def check(width, seed=180701):
    name = f"width_bank:w{width}"
    a = build_model(name, seed=seed)
    b = build_model(name + "_gate", seed=seed)
    left, right = a.state_dict(), b.state_dict()
    if right.keys() - left.keys() != {"ffn.gate.weight"}:
        raise ValueError("unexpected parameter difference")
    for key, value in left.items():
        if not torch.equal(value, right[key]):
            raise ValueError(f"initial mismatch at {key}")
    for key in ("G", "U", "D", "maps"):
        print(width, key, hashlib.sha256(left["ffn."+key].numpy().tobytes()).hexdigest())


if __name__ == "__main__":
    for w in (640, 512):
        check(w)
