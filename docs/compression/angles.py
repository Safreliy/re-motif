"""Screen distinct physical tiles from an XVIII bank checkpoint. No training or edits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment


def analyze(bank, role):
    n, h, d = bank.shape
    # D is stored transposed. Axis 1 always corresponds to hidden channels.
    assert (n, h, d) == (48, 128, 1024)
    flat = torch.nn.functional.normalize(bank.flatten(1), dim=1)
    raw = flat @ flat.T
    unit = torch.nn.functional.normalize(bank.reshape(-1, d), dim=1)
    # Signed scaling for linear U or D, positive only for G before SiLU.
    if role != "G":
        raw = raw.abs()
    raw = raw[torch.triu_indices(n,n,1).unbind()]
    norms = bank.flatten(1).norm(dim=1)
    aligned, nearest, best = [], [], None
    for i in range(n):
        a = bank[i] @ bank.flatten(0, 1).T
        b = unit[i*h:(i+1)*h] @ unit.T
        if role != "G":
            a, b = a.abs(), b.abs()
        # Generous search for one donor channel anywhere, excluding identity.
        b[:, i*h:(i+1)*h].fill_diagonal_(-1)
        nearest.extend(b.max(1).values.tolist())
        for j in range(i+1,n):
            pair = a[:, j*h:(j+1)*h].numpy()
            rows, cols = linear_sum_assignment(pair, maximize=True)
            score = float(pair[rows,cols].sum() / float(norms[i]*norms[j]))
            aligned.append(score)
            if best is None or score > best[0]:
                best = (score, i, j)
    def stats(cosines):
        val = max(cosines)
        return dict(count=len(cosines), max_cos=round(val,6),
                    min_angle_deg=round(math.degrees(math.acos(min(1,val))),3),
                    within_15_deg=sum(v>=math.cos(math.radians(15)) for v in cosines))
    return dict(raw_pairs=stats(raw.tolist()), permuted_pairs=stats(aligned),
                best_permuted_pair=best[1:], nearest_channels=stats(nearest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    print(json.dumps(dict(sha256=digest, roles={
        role: analyze(state["ffn."+role].float(),role) for role in "GUD"
    }), indent=2))
