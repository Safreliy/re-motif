"""Post-hoc projection. The validation targets here are for diagnosis only."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from capture import FILES, LAYER, N, mlp, verify
from evaluate import SEEN, UNSEEN, operator, quant


def project(phi, y, per_token):
    """Smallest squared error in the bank span, with unrestricted real links."""
    if not per_token:
        phi, y = phi.flatten(0, 1), y.flatten()
    transpose = phi.transpose(-2, -1)
    gram = transpose @ phi
    rhs = transpose @ y.unsqueeze(-1)
    # Full-rank check prevents silently using a truncated pseudoinverse.
    ev = torch.linalg.eigvalsh(gram)
    assert (ev[..., 0] > ev[..., -1] * 1e-12).all()
    c = torch.linalg.solve(gram, rhs)
    residual = y - (phi @ c).squeeze(-1)
    torch.testing.assert_close(transpose @ residual.unsqueeze(-1), torch.zeros_like(rhs),
                               atol=1e-8, rtol=0.)
    return (residual.square().sum() / y.square().sum()).item()


@torch.inference_mode()
def diagnostic(d):
    verify(d)
    torch.set_num_threads(4)
    a = torch.load(d/'activation.pt', weights_only=True, map_location='cpu')
    assert a['files'] == FILES and a['layer'] == LAYER
    x = a['z'].flatten(0, 1)
    assert x.shape == (64*N, 1024)
    gate, up, down = a['weights']
    full = mlp(x, gate, up, down)
    g = {b: F.silu(x @ quant(gate,b).T) for b in range(2,6)}
    u = {b: x @ quant(up,b).T for b in range(2,6)}
    fit, query = slice(0,32*N), slice(48*N,64*N)
    atoms = []
    for i,j in SEEN:
        y = full[fit] - (g[i][fit]*u[j][fit]) @ down.T
        left,right = operator(x[fit], y)
        atoms.append((x @ left @ right)[query])
    phi = torch.stack(atoms, -1).double()
    report = {}
    for i,j in UNSEEN:
        y = (full - (g[i]*u[j]) @ down.T)[query].double()
        static = project(phi, y, False)
        dynamic = project(phi, y, True)
        assert 0 <= dynamic <= static <= 1
        report[f'{i}/{j}'] = dict(static_sse=static, tokenwise_sse=dynamic)
    return report


if __name__ == '__main__':
    result = diagnostic(Path(sys.argv[1]))
    print(result)
    Path(__file__).with_name('ceiling.json').write_text(
        json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
