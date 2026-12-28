"""Post-hoc evaluation only: isolate the interaction term with oracle responses."""
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from capture import FILES, LAYER, N, verify
from evaluate import SEEN, UNSEEN, prior, quant


@torch.inference_mode()
def diagnostic(d):
    verify(d)
    torch.set_num_threads(4)
    a = torch.load(d/'activation.pt', weights_only=True, map_location='cpu')
    assert a['files'] == FILES and a['layer'] == LAYER
    x = a['z'][48:].flatten(0, 1)
    assert x.shape == (16*N, 1024)
    gate, up, down = a['weights']
    g, u = F.silu(x @ gate.T), x @ up.T
    g, u, w = g.double(), u.double(), down.T.double()
    original = (g*u) @ w
    dg = {i:g-F.silu(x @ quant(gate, i).T).double() for i in range(2,6)}
    du = {j:u-(x @ quant(up, j).T).double() for j in range(2,6)}

    def terms(i, j):
        true = original-((g-dg[i])*(u-du[j])) @ w
        interaction = -(dg[i]*du[j]) @ w
        return true, interaction

    bank = [terms(i, j) for i,j in SEEN]
    result = {}
    for pair in UNSEEN:
        r, h = terms(*pair)
        c = prior(pair)
        gap = r - sum(wgt*b[0] for wgt,b in zip(c,bank))
        predicted = h - sum(wgt*b[1] for wgt,b in zip(c,bank))
        torch.testing.assert_close(gap, predicted, atol=1e-10, rtol=1e-10)
        result['%d/%d' % pair] = dict(
            oracle_relative_sse=(gap.square().sum()/r.square().sum()).item(),
            identity_max_abs=(gap-predicted).abs().max().item())
    return result


if __name__ == '__main__':
    result = diagnostic(Path(sys.argv[1]))
    print(result)
    Path(__file__).with_name('interaction.json').write_text(
        json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
