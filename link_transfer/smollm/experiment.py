"""Leave one matching out. All fits use only open Q5-fit activations."""
import itertools
import json
import sys
from pathlib import Path

import torch as t
import torch.nn.functional as F

from capture import LAYERS

BITS = range(2, 6)
PAIRS = list(itertools.product(BITS, repeat=2))
RANK = 4


def quant(w, bits):
    g = w.reshape(-1, 64)
    lo = g.amin(1, keepdim=True)
    step = ((g.amax(1, keepdim=True) - lo) / (2**bits - 1)).clamp_min(1e-8)
    codes = ((g - lo) / step).round().clamp(0, 2**bits - 1)
    return (lo.bfloat16().float() + codes * step.bfloat16().float()).reshape_as(w)


def operator(x, y):
    # Original pilot. For the private few-shot baseline, the SVD of the
    # smoothed predictions is a heuristic, not the exact rank-constrained fit.
    x, y = x.double(), y.double()
    ridge = .1 * x.square().sum() / min(x.shape)
    if len(x) < x.shape[1]:
        k = x @ x.T
        factor = t.linalg.solve(k + ridge*t.eye(len(x)), y)
        w = x.T @ factor
        _, _, v = t.linalg.svd(k @ factor, full_matrices=False)
        basis = v[:RANK].T
    else:
        gram = x.T @ x
        cross = x.T @ y
        w = t.linalg.solve(gram + ridge*t.eye(len(gram)), cross)
        basis = t.linalg.eigh(cross.T @ w)[1][:, -RANK:]
    return [(w @ basis).half().float(), basis.T.half().float()]


def address(pair):
    return t.tensor([int(pair[i] == b) for i in (0, 1) for b in BITS], dtype=t.float64)


def combine(phi, y, prior):
    p = phi.flatten(0, 1).double()
    gram = p.T @ p
    ridge = .03 * gram.diag().mean()
    alpha = t.linalg.solve(gram + ridge*t.eye(len(gram)), p.T @ y.flatten().double() + ridge*prior)
    return alpha.half().float()


def evaluate(layer, data):
    x = data['x'].flatten(0, 1)
    gate, up, down = [data[k] for k in ('gate', 'up', 'down')]
    original = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
    g = {b: F.silu(x @ quant(gate, b).T) for b in BITS}
    u = {b: x @ quant(up, b).T for b in BITS}
    train = slice(0, 64*32)
    query = slice(80*32, 112*32)
    # Separate per-pair fits are cached across folds. Each fold reads exactly
    # its 12 training adapters, never an adapter for the four excluded pairs.
    err = {p: original - (g[p[0]] * u[p[1]]) @ down.T for p in PAIRS}
    atoms = {p: operator(x[train], err[p][train]) for p in PAIRS}
    for shift in range(4):
        excluded = [p for p in PAIRS if (p[1]-p[0]) % 4 == shift]
        seen = [p for p in PAIRS if p not in excluded]
        assert len(seen) == 12 and len(excluded) == 4
        design = t.stack([address(p) for p in seen])
        inv = t.linalg.pinv(design)
        def responses(z):
            return t.stack([z @ atoms[p][0] @ atoms[p][1] for p in seen], -1)
        phi = responses(x[query])
        for pair in excluded:
            target = err[pair][query]
            prior = address(pair) @ inv
            assert t.allclose(prior @ design, address(pair))
            for shot in (0, 4, 16):
                ids = 32*t.arange(64, 64+shot)+15
                assert not len(ids) or int(ids.max()) < query.start
                weights = {'mean': t.full((12,), 1/12), 'factor': prior}
                predictions = {'none': t.zeros_like(target)}
                if shot:
                    support = err[pair][ids]
                    src = responses(x[ids])
                    best = (src - support[..., None]).square().sum((0, 1)).argmin()
                    weights['donor'] = F.one_hot(best, 12)
                    weights['links'] = combine(src, support, t.zeros_like(prior))
                    weights['factor_links'] = combine(src, support, prior)
                    a, b = operator(x[ids], support)
                    predictions['private'] = x[query] @ a @ b
                predictions.update({name: phi @ w.half().float() for name, w in weights.items()})
                loss = {k: (v-target).square().sum().item() / target.square().sum().item()
                        for k, v in predictions.items()}
                assert all(0 <= v < 1e6 for v in loss.values())
                yield dict(layer=layer, shift=shift, pair=pair, support=shot, error=loss)


@t.no_grad()
def main(folder):
    t.set_num_threads(1)
    rows = []
    for layer in LAYERS:
        data = t.load(folder/f'layer{layer}.pt', weights_only=True, map_location='cpu')
        rows.extend(evaluate(layer, data))
    assert len(rows) == len(LAYERS)*48
    result = {'rank': RANK, 'layers': LAYERS, 'fit_documents': 64, 'query_documents': 32,
              'tokens_per_query_document': 32, 'link_bytes': 24, 'bank_bytes': 12*2*RANK*576*2,
              'rows': rows}
    for shot in (0, 4, 16):
        block = [r['error'] for r in rows if r['support'] == shot]
        means = {k: sum(r[k] for r in block)/len(block) for k in block[0]}
        result[f'macro_{shot}'] = means
        print(shot, means)
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name('results.json')
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
