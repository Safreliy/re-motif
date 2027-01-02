"""CPU checks for Qwen3 overlay parity and batch overlap rules."""

from hashlib import sha256
import json

import torch

from data import rolling, screen, Window
from mount import Format, Projection, fit, pack_ids, unpack_ids


def rejected(action, error):
    try:
        action()
    except error:
        return
    raise AssertionError("invalid input was accepted")


def check_mount():
    torch.manual_seed(41341)
    torch.set_num_threads(1)
    fmt = Format((0, 1), 128, 256)
    parent = "ab" * 32
    sources = [torch.nn.Linear(256, 144, bias=False, dtype=torch.bfloat16) for _ in fmt.mounts]
    patches = [Projection(source.requires_grad_(False), fmt) for source in sources]
    vq = fmt.encode("vq", parent, (fit(p.native, 41341 + i) for i, p in enumerate(patches)))
    vq_parent = sha256(vq).hexdigest()
    for patch, fields in zip(patches, fmt.decode("vq", parent, vq), strict=True):
        patch.load_base(fields)
    sample = torch.randn(2, 256, dtype=torch.bfloat16)
    for kind in ("address", "vq_lora", "bf16_lora"):
        for index, (patch, (_, rank)) in enumerate(zip(patches, fmt.records(kind), strict=True)):
            initial = patch.native if kind == "bf16_lora" else patch.base
            params = patch.reset_training(kind, rank, 41341 + index)
            with torch.no_grad():
                assert torch.equal(patch.overlay(), initial)
            opt = torch.optim.AdamW(params, lr=0.06)
            loss = patch(sample).float().square().mean()
            loss.backward()
            assert all(param.grad is not None for param in params)
            assert any(torch.count_nonzero(param.grad) > 0 for param in params)
            opt.step()
        with torch.no_grad():
            overlay_parent = parent if kind == "bf16_lora" else vq_parent
            content = fmt.encode(kind, overlay_parent, (p.export() for p in patches))
            assert len(content) == fmt.ledger(kind)["total"]
            fields = fmt.decode(kind, overlay_parent, content)
            for patch, section, (_, rank) in zip(patches, fields, fmt.records(kind), strict=True):
                weights = patch.overlay()
                before = patch(sample)
                patch.deploy(kind, section, rank)
                assert torch.equal(weights, patch.overlay())
                assert torch.equal(before, patch(sample))
                patch.enabled = False
                assert torch.equal(patch.source(sample), patch(sample))
                patch.enabled = True
            rejected(lambda: fmt.decode(kind, "cd" * 32, content), ValueError)
            rejected(lambda: fmt.decode(kind, overlay_parent, content[:-1]), ValueError)
            rejected(lambda: fmt.decode(kind, overlay_parent, content + b"\0"), ValueError)
    test = torch.arange(16)
    assert torch.equal(test, unpack_ids(pack_ids(test)))
    full = Format()
    address = full.ledger("address")
    lora = full.ledger("vq_lora")
    assert (address["total"], lora["total"], full.ranks()) == (147554, 147042, (7, 7, 7, 7, 7, 6))
    assert address["total"] - lora["total"] < 2 * (full.rows + full.width)
    return {"address": address, "vq_lora": lora, "vq": full.ledger("vq"), "ranks": full.ranks()}


def check_overlap():
    first = Window("chapter", tuple(range(129)))
    second = Window("chapter", tuple(range(120, 249)))
    third = Window("other", tuple(range(300, 429)))
    exclusion = set(rolling([999, *range(16), 998]))
    selected, counts = screen([first, second, third], exclusion)
    assert selected == [second, third]
    assert counts == {"before": {"chapter": 2, "other": 1}, "after": {"chapter": 1, "other": 1}}
    rejected(lambda: screen([first, third], exclusion), ValueError)


if __name__ == "__main__":
    check_overlap()
    print(json.dumps({"mount": check_mount(), "overlap": "pass"}, sort_keys=True))
