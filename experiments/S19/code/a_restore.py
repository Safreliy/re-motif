"""Restore an A S17-format donor as inference or as editable routed tensors."""
from pathlib import Path

from a_inputs import bind_inputs, digest


def restore(path, expected_sha256, *, learned=False):
    bind_inputs()
    import torch
    from codec_s17 import ROUTED, decode_bytes, encode
    from model_s17 import INVENTORY, RoutedLM

    raw = Path(path).read_bytes()
    if digest(raw) != expected_sha256:
        raise ValueError("A donor SHA mismatch")
    inference, pack = decode_bytes(raw)
    if pack.kind != ROUTED or encode(pack)[0] != raw:
        raise ValueError("A donor is not a canonical routed package")
    if not learned:
        return inference, pack

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        model = RoutedLM("static", learned=True)
        state = model.state_dict()
        for name, value in pack.dense.items():
            state[name].copy_(value)
        model.router.copy_(pack.router)
        model.bank.zero_()
        model.bank[:len(pack.books)].copy_(pack.books)
        for part, ids, scale in zip(model.projection_modules(), pack.codes, pack.affine, strict=True):
            part.ids.copy_(ids)
            part.base_scale = scale.clone()
            part.scale_delta.zero_()
            part.logits.copy_(0.01 * torch.nn.functional.one_hot(ids, 16).float())
        if model.bank.shape[0] != INVENTORY:
            raise AssertionError("Unexpected editable donor bank capacity")
    return model.eval(), pack
