"""CPU diagnostic. Run as python test_dense_mapping.py > mapping.json."""
import json
import unittest

import torch
from torch.nn import functional as F
if __package__:
    from .model import Model, Config
else:
    from model import Model, Config


def mapped(model, read):
    """View dense weights, gradients or moments in the independent layout."""
    cfg = model.cfg
    parts = {name: read(p) for name, p in model.named_parameters()
             if not name.startswith("ffn.")}
    up, down = [], []
    for a, b in model.ffn.units:
        # [gate all ports, value all ports] -> [port, gate/value, width, d].
        w = read(a.weight).reshape(2, cfg.ports, -1, cfg.d).transpose(0, 1)
        up.append(w.flatten(1, 2))
        down.append(read(b.weight).reshape(cfg.d, cfg.ports, -1).transpose(0, 1))
    parts["ffn.bank.up"] = torch.cat(up)
    parts["ffn.bank.down"] = torch.cat(down)
    return parts


def difference(dense, independent, left, right):
    a = mapped(dense, left)
    b = {name: right(p) for name, p in independent.named_parameters()}
    assert a.keys() == b.keys()
    return max(float((a[k]-b[k]).abs().max()) for k in a)


def transfer(seed=17):
    torch.manual_seed(seed)
    d = Model(Config(kind="dense", seed=seed)).double()
    i = Model(Config(kind="independent", seed=seed)).double()
    with torch.no_grad():
        src = mapped(d, torch.Tensor.detach)
        for name, p in i.named_parameters():
            p.copy_(src[name])
    ids = torch.randint(d.cfg.vocab, (2, 33))
    opts = [torch.optim.AdamW(m.parameters(), lr=.003, weight_decay=.1,
                              betas=(.9,.95), foreach=False) for m in (d, i)]
    x = torch.randn(2, 32, d.cfg.d, dtype=torch.float64)
    with torch.no_grad():
        ffn_error = max(float((d.ffn(x,k)-i.ffn(x,k)).abs().max()) for k in range(d.cfg.layers))
    y, z = [m(ids[:, :-1]) for m in (d, i)]
    logit_error = float((y-z).detach().abs().max())
    for pred in (y,z):
        F.cross_entropy(pred.flatten(0,1), ids[:,1:].flatten()).backward()
    grad_error = difference(d, i, lambda p:p.grad, lambda p:p.grad)
    norms = [float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)) for m in (d,i)]
    for o in opts:
        o.step()
    moments = {key: difference(d, i, lambda p: opts[0].state[p][key],
                               lambda p: opts[1].state[p][key])
               for key in ("exp_avg","exp_avg_sq")}
    with torch.no_grad():
        after = float((d(ids[:, :-1])-i(ids[:, :-1])).abs().max())
    return dict(seed=seed, norms=norms, max_abs=dict(
        ffn=ffn_error, logits=logit_error, gradients=grad_error, **moments,
        parameters=difference(d,i,torch.Tensor.detach,torch.Tensor.detach), logits_after=after))


@torch.no_grad()
def scales(seed):
    rng = torch.Generator().manual_seed(13004)
    x = F.rms_norm(torch.randn(4,64,256,generator=rng), (256,))
    result = {}
    for kind in ("dense","independent","shared","hier","flat"):
        torch.manual_seed(seed)
        model = Model(Config(kind=kind, seed=seed))
        ffn = model.ffn
        if kind == "dense":
            weights = mapped(model, torch.Tensor.detach)
            up, down = weights["ffn.bank.up"], weights["ffn.bank.down"]
        else:
            up, down = ffn.bank.up, ffn.bank.down
        outputs = torch.stack([ffn(x, layer) for layer in range(model.cfg.layers)])
        result[kind] = dict(up_std=float(up.std()), down_std=float(down.std()),
                            ffn_rms=float(outputs.square().mean().sqrt()),
                            layer_rms=outputs.square().mean((1,2,3)).sqrt().tolist())
        if kind in ("hier", "flat"):
            first = torch.stack([ffn.bank(x, row.chunk(2)[0]) for row in ffn.routes])
            result[kind]["first_rms"] = float(first.square().mean().sqrt())
    return result


class DenseTransfer(unittest.TestCase):
    def test_update(self):
        stats = transfer()
        for key, value in stats["max_abs"].items():
            self.assertLess(value, 1e-9, key)
        self.assertGreater(min(stats["norms"]), 1.)

    def test_init(self):
        data = scales(17)
        for k in ("independent","shared"):
            for field in ("up_std","down_std","ffn_rms"):
                self.assertAlmostEqual(data[k][field]/data["dense"][field], 1., delta=.03)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(dict(torch=str(torch.__version__), device="cpu", dtype="float64",
                          transfer=transfer(), init_dtype="float32",
                          init={s: scales(s) for s in (17,29,43)}), indent=2))
