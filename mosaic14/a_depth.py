"""Initialization diagnostic. No corpus, checkpoints, test split or CUDA required."""
import json
import torch
from torch.nn import functional as F
if __package__:
    from .a_configs import MODELS
    from .model import Config, Model
else:
    from a_configs import MODELS
    from model import Config, Model


def rms(t):
    return t.detach().double().square().mean().sqrt().item()


def measure(name, depth, seed):
    cfg = Config(**MODELS[name], seed=seed, layers=depth)
    torch.manual_seed(seed)
    net = Model(cfg)
    tokens = torch.randint(cfg.vocab, (1,cfg.seq+1), generator=torch.Generator().manual_seed(seed))
    calls, outputs = [], []

    def bank_hook(_, args, result):
        result.retain_grad()
        calls.append((args[0],result))

    def layer_hook(_, args, result):
        result.retain_grad()
        outputs.append(result)

    net.ffn.bank.register_forward_hook(bank_hook)
    for layer in net.layers:
        layer.register_forward_hook(layer_hook)
    logits = net(tokens[:,:-1])
    loss = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten())
    loss.backward()
    assert len(calls)==2*depth
    rows = []
    for i, residual in enumerate(outputs):
        (x,a),(inner,b) = calls[2*i:2*i+2]
        rows.append(dict(residual=rms(residual), x=rms(x), a=rms(a),
                         inner=rms(inner), b=rms(b), grad_a=rms(a.grad),
                         grad_b=rms(b.grad), grad_residual=rms(residual.grad)))
    return dict(model=name, depth=depth, seed=seed, loss=loss.item(), layers=rows,
                grad_ratio=rows[0]['grad_residual']/rows[-1]['grad_residual'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    for seed in (223, 227, 229):
        for depth in (6,12,24):
            for name in ('hier_both','a_no_skip','a_native_scale','a_neither','a_no_norm','a_half'):
                print(json.dumps(measure(name,depth,seed),allow_nan=False),flush=True)
