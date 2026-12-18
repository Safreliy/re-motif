"""Conditional paired dev intervals for the last step of bank.trajectory."""
import csv
import sys
from pathlib import Path
import numpy as np
from .trajectory import COLUMNS, blocks, read, trajectory


def intervals(root):
    final = list(trajectory(root))[-1]  # validate data signatures and document order
    grouped = blocks(root)
    docs = [[read(p)["dev"]["docs"] for p in paths] for paths in grouped.values()]
    tokens = np.array([d["tokens"] for d in docs[0][0]])
    n,g,m,h = np.array([[[d["nll_sum"] for d in row] for row in seed]
                        for seed in docs]).transpose(1,0,2)
    rng = np.random.Generator(np.random.PCG64(170717))
    idx = rng.integers(len(tokens),size=(10000,len(tokens)))
    for i,x in enumerate((g-n,h-m,m-n,h-g,h-m-g+n)):
        avg = x.mean(axis=0)
        pooled = 100*np.expm1(avg.sum()/tokens.sum())
        np.testing.assert_allclose(pooled,final[3+i],atol=1e-10)
        draws = 100*np.expm1(avg[idx].sum(1)/tokens[idx].sum(1))
        seed_effects = 100*np.expm1(x.sum(1)/tokens.sum())
        yield (COLUMNS[i],len(x),pooled,*np.percentile(draws,[2.5,97.5]),
               seed_effects.std(ddof=1) if len(x)>1 else None)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["contrast","seeds","pooled_pct","low_pct","high_pct","sd_seed_pp"])
    writer.writerows(intervals(Path(sys.argv[1])))
