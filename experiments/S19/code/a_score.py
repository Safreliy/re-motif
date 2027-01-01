"""Paired hard-model WT scoring by document."""
from math import fsum, log


def score(model, panel):
    import numpy as np
    import torch
    from torch.nn import functional as F

    totals = np.zeros(len(panel.documents), dtype=np.float64)
    counts = np.zeros(len(panel.documents), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(panel.values), 32):
            values = torch.from_numpy(panel.values[start:start + 32].astype(np.int64))
            x, y = values[:, :-1], values[:, 1:]
            window_nll = F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
            owners = panel.document_index[start:start + len(values)]
            np.add.at(totals, owners, window_nll.double().sum(dim=1).numpy())
            np.add.at(counts, owners, y.shape[1])
    docs = [{"document_sha256": key, "group_sha256": group, "nll_sum": float(total),
             "target_bytes": int(count)}
            for (key, group), total, count in zip(panel.documents, totals, counts, strict=True)]
    nll, targets = fsum(totals), int(counts.sum())
    return {"nll_sum": nll, "target_bytes": targets, "bits_per_byte": nll / (targets * log(2)),
            "documents": docs}
