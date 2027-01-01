"""Run a synthetic Q11 backward pass and verify the size-matched exports."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "pilot"))
import causal


def main():
    torch.manual_seed(2027)
    torch.set_num_threads(2)
    causal.layout(256)
    source_positions = np.arange(447, dtype="<i4")
    token_ids = torch.randint(0, 512, (2, causal.T))
    net = causal.Net(6).eval()
    for kind in ("private", "scalar", "postvq"):
        bank = causal.Bank("private" if kind == "postvq" else kind, 6, grid=True)
        if kind == "postvq":
            dense = causal.Bank("postvq", 6)
            bank = causal.Bank("private", 6, dense.w, grid=True)
        logits = net(token_ids, bank())
        logits.square().mean().backward()
        for param in bank.parameters():
            assert param.grad is not None and param.grad.isfinite().all()
        with torch.no_grad():
            package, ledger, materialized = causal.export(net, bank, source_positions)
            assert len(package) == sum(ledger.values()) == 5_479_167
            decoded_tokens, reloaded, weights = causal.reload(package, "cpu")
            assert np.array_equal(source_positions, decoded_tokens)
            assert torch.equal(materialized, weights)
            assert reloaded(token_ids, weights).shape == logits.shape
    print("Q11 synthetic backward, byte ledger and reload passed")


if __name__ == "__main__":
    main()
