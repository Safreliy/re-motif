"""Address sensitivity on the same dev documents, with exact restoration."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch


def plan():
    yield 'base', []
    for i in range(8):
        yield 'drop', [i]
    for i in range(2):
        yield 'drop_type', list(range(i, 8, 2))
        yield 'swap_addresses', [i, i+4, i+2, i+6]
    yield 'swap_gates', list(range(8))
    yield 'swap_matched', list(range(8))
    yield 'restored', []


@torch.no_grad()
def exchange(bank, ids, matched=False):
    """Move gate, value and down channels together, never raw storage slots."""
    up = bank.up.flatten(0, 1)
    down = bank.down.transpose(0, 1).flatten(1)
    widths = bank.widths

    def address(i):
        w = widths[i%2]
        off = (i//2)*sum(widths) + (widths[0] if i%2 else 0)
        n = min(widths) if matched else w
        return (up[2*off:2*off+n], up[2*off+w:2*off+w+n], down[:,off:off+n])

    for i, j in zip(ids[::2], ids[1::2]):
        for a, b in zip(address(i), address(j)):
            tmp = a.clone()
            a.copy_(b)
            b.copy_(tmp)
    bank.down.copy_(down.reshape_as(bank.down.transpose(0, 1)).transpose(0, 1))


@torch.no_grad()
def probe(model, evaluate):
    f = model.ffn
    graph = f.graph()
    if graph.get('kind') != 'hetero' or len(graph['addresses']) != 8:
        raise ValueError('expected B with eight addresses')
    b = f.bank
    if b.drop is not None:
        raise ValueError('expected intact bank')
    gates, training = b.gates, model.training
    original = (b.up.clone(), b.down.clone())
    rows = []
    try:
        model.eval()
        for op, ids in plan():
            b.up.copy_(original[0])
            b.down.copy_(original[1])
            b.gates, b.drop = gates, None
            if op.startswith('drop'):
                b.drop = set(ids)
            if op in ('swap_addresses', 'swap_matched'):
                exchange(b, ids, matched=op == 'swap_matched')
            if op == 'swap_gates':
                b.gates = gates[::-1]
            result = evaluate(model.eval())
            n, loss = int(result['n_tokens']), float(result['nll_sum'])
            nll = loss / n
            if not rows:
                base = nll
            if not math.isfinite(nll) or (rows and n != rows[0]['n_tokens']):
                raise ValueError('nonfinite NLL or different dev sample')
            rows.append(dict(op=op, ids=ids, gates=b.gates, routes=f.routes.tolist(),
                             n_tokens=n, nll_sum=loss, ppl=math.exp(nll), docs=result.get('docs', []),
                             delta_nats=nll-base, ppl_change_pct=100*math.expm1(nll-base)))
    finally:
        b.up.copy_(original[0])
        b.down.copy_(original[1])
        b.gates, b.drop = gates, None
        model.train(training)
    if abs(rows[-1]['delta_nats']) > 1e-6:
        raise RuntimeError('dev score changed after restoring graph')
    return rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(ckpt, data, docs=8, device='cuda'):
    if __package__:
        from .model import Config, Model
        from .train import evaluate
    else:
        from model import Config, Model
        from train import evaluate
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    cfg = state['config']
    digest = sha(data/'data.json')
    if docs < 0 or digest != state['data_sha256'] or state['step'] != cfg['steps']:
        raise ValueError('expected final checkpoint on specified dataset, docs >= 0')
    m = Model(Config(**dict(cfg['model'], seed=cfg['seed'])))
    m.load_state_dict(state['model'])
    m.to(device)
    amp = cfg.get('bf16', device.startswith('cuda'))
    start = time.perf_counter()
    rows = probe(m, lambda net: evaluate(net, data, 'dev', cfg['batch'],
                 cfg.get('seq', m.cfg.seq), device, amp, docs))
    return dict(probe_version=2, split='dev', docs=docs, device=device, amp=amp, graph=m.graph(),
                elapsed_s=time.perf_counter()-start, data_sha256=digest,
                checkpoint_sha256=sha(ckpt), config=cfg, step=state['step'], rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ckpt','data','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--docs', type=int, default=8)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    result = run(args.ckpt, args.data, args.docs, args.device)
    with args.out.open('x', encoding='utf8') as file:
        json.dump(result, file, allow_nan=False)
