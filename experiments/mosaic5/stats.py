"""Cell-paired inference for Mosaic V. Input units are percent, not fractions."""
from functools import lru_cache
from itertools import product

import numpy as np

REPS = 50000
PRIMARY = {"spatial_growth": 1, "spatial_static": -1}
SECONDARY = {
    "space_base": {"spatial_static": 1, "local_static": -1},
    "space_growing": {"spatial_growth": 1, "local_growth": -1},
    "growth_local": {"local_growth": 1, "local_static": -1},
    "interaction": {**PRIMARY, "local_growth": -1, "local_static": 1},
}


@lru_cache(maxsize=6)
def weights(shape):
    """Rows are multiplicities in Cartesian resamples, ordered task, bank, repeat."""
    rng = np.random.Generator(np.random.PCG64(5005))
    w = np.ones((REPS, 1), dtype=np.int32)
    for n in shape:
        if n > 1:
            indices = rng.integers(n, size=(REPS, n))
            counts = np.eye(n, dtype=np.int32)[indices].sum(axis=1, dtype=np.int32)
            w = (w[:, :, None] * counts[:, None, :]).reshape(REPS, -1)
    w.flags.writeable = False
    return w


def describe(points, family=1):
    """Input mapping (task, bank, repeat) -> scalar, all of one domain and K."""
    if not points or family < 1 or not all(len(k) == 3 for k in points):
        raise ValueError("Expected nonempty cells and positive family size")
    axes = [sorted(set(a)) for a in zip(*points)]
    if "c10all" in axes[0] and len(axes[0]) != 1:
        raise ValueError("Cannot pool CIFAR-10 and CIFAR-100")
    shape = tuple(map(len, axes))
    cells = sorted(points)
    x = np.asarray([points[k] for k in cells], dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite scalar cells")
    complete = len(cells) == int(np.prod(shape))
    out = dict(axes=axes, cells=len(cells), mean=float(x.mean()), rectangle=complete,
               ci95=None, ci_adjusted=None, family=family,
               per_task={t: float(np.mean([points[k] for k in cells if k[0] == t]))
                         for t in axes[0]})
    if complete and len(cells) > 1:
        draws = np.einsum("ij,j->i", weights(shape), x) / len(cells)
        q = .025/family
        lo, hi, adj_lo, adj_hi = np.quantile(draws, [.025, .975, q, 1-q]).tolist()
        out.update(ci95=[lo, hi], ci_adjusted=[adj_lo, adj_hi])
    return out


def contrast(records, terms, family=1):
    """Only combine paired cells. Unpaired cells remain listed for disclosure."""
    selected = [set(records[m]) for m in terms]
    common = set.intersection(*selected)
    points = {k: sum(coef*records[m][k] for m, coef in terms.items()) for k in common}
    result = describe(points, family)
    result["unpaired"] = sorted(set.union(*selected) - common)
    result["terms"] = terms
    return result


def matrix(records):
    results = {m: describe(cells) for m, cells in sorted(records.items())}
    comparisons = {}
    for label, terms in {"growth_spatial": PRIMARY, **SECONDARY}.items():
        if set(terms).issubset(records) and set.intersection(*(set(records[m]) for m in terms)):
            comparisons[label] = contrast(records, terms, 4 if terms is PRIMARY else 8)
    return dict(methods=results, effects=comparisons)


def decision(effect, domain, bits=None):
    """Success under the registered design, assuming hard replay and K=100."""
    if domain not in ("c100", "c10"):
        raise ValueError(domain)
    tasks = [f"c{n}" for n in range(12, 20)] if domain == "c100" else ["c10all"]
    axes = [tasks, list(range(5)), list(range(3))]
    if (effect["axes"] != axes or effect["unpaired"] or not effect["rectangle"]
            or effect["terms"] != PRIMARY or effect["family"] != 4):
        raise ValueError("Not the full primary design")
    lo = effect["ci_adjusted"][0]
    accuracy = effect["mean"] >= 2 and lo > 0
    savings = None
    if bits is not None:
        if any(set(bits[m]) != set(product(*axes)) for m in PRIMARY):
            raise ValueError("Mismatched budget cells")
        sizes = {m: np.mean(list(bits[m].values())) for m in PRIMARY}
        if not all(np.isfinite(v) and v > 0 for v in sizes.values()):
            raise ValueError("Invalid sizes")
        savings = float(100*(1-sizes["spatial_growth"]/sizes["spatial_static"]))
    return dict(accuracy=accuracy, saving_pct=savings,
                compression=None if savings is None else savings >= 25 and lo > -1)
