"""Exact layout and tile fitter from S2 H4, with a self-contained synthetic demo.

The original evaluator and model loader are omitted.
"""
import numpy as np


CELLS = {
    "coarse-low": (384, 192, 192, 18),
    "coarse-high": (384, 192, 384, 9),
    "fine-low": (128, 64, 192, 6),
    "fine-high": (128, 64, 384, 3),
}
ELEMENTS = 17280
PHASE = 16


def layout(cell):
    height, width, bound, rank = CELLS[cell]
    tiles = [(r, r + height, c, c + width) for r in range(0, 384, height)
             for c in range(0, bound, width)]
    assert len(tiles) * rank * (2 * height + width) == ELEMENTS
    return tiles, rank


def fit_tile(target, initial, low, scale, rank, shared):
    """Use the same Gram/spectrum search budget on either trajectory."""
    codes = initial.copy()
    height, width = target.shape[1:]
    correction = None
    wide_rank = rank * (2 * height + width) // (height + width)
    assert wide_rank * (height + width) == rank * (2 * height + width)
    for step in range(PHASE + 1):
        decoded = low + codes * scale
        residual = (target - decoded).astype(np.float64)
        grams = residual.transpose(0, 2, 1) @ residual
        values, vectors = np.linalg.eigh(grams)
        _, joint = np.linalg.eigh(grams.sum(axis=0))
        flat = np.argsort(values, axis=None)[-wide_rank:]
        allocated = np.bincount(flat // width, minlength=2)
        basis = joint[:, -rank:].T
        joint_left = (residual @ basis.T).astype("<f2")
        joint_right = basis.astype("<f2")
        joint_delta = joint_left.astype(np.float64) @ joint_right.astype(np.float64)
        private_factors, private_deltas = [], []
        for site, count in enumerate(allocated):
            basis = vectors[site, :, width - count:].T
            left = (residual[site] @ basis.T).astype("<f2")
            right = basis.astype("<f2")
            private_factors.extend([left, right])
            private_deltas.append(left.astype(np.float64) @ right.astype(np.float64))
        private_delta = np.stack(private_deltas)
        if shared:
            correction, factors, ranks = joint_delta, (joint_left, joint_right), (rank, 0)
        else:
            correction, factors = private_delta, private_factors
            ranks = tuple(int(r) for r in allocated)
        if step < PHASE:
            codes = np.clip(np.rint((target - correction - low) / scale), 0, 15).astype(np.uint8)
    return codes, correction, ranks, np.concatenate([x.ravel() for x in factors])


def demo():
    """Run one fine tile from the H4 grid on synthetic gate/up weights."""
    tiles, rank = layout("fine-high")
    r, end, c, stop = tiles[0]
    rng = np.random.default_rng(12)
    target = rng.normal(0, 0.4, (2, end - r, stop - c))
    low = np.full((2, end - r, 1), -1.2)
    scale = np.full_like(low, 0.16)
    initial = np.clip(np.rint((target - low) / scale), 0, 15).astype(np.uint8)
    outputs = {
        arm: fit_tile(target, initial, low, scale, rank, arm == "shared")
        for arm in ("shared", "private")
    }
    if outputs["shared"][3].nbytes != outputs["private"][3].nbytes:
        raise ValueError("H4 shared/private factor storage differs")

    _, shared_delta, _, payload = outputs["shared"]
    height, width = target.shape[1:]
    split = 2 * height * rank
    left = payload[:split].astype(np.float64).reshape(2, height, rank)
    basis = payload[split:].astype(np.float64).reshape(rank, width)
    x = rng.normal(size=width)
    if not np.allclose(left @ (basis @ x), shared_delta @ x):
        raise ValueError("One shared projection disagrees with the dense tile correction")

    for arm, (codes, correction, ranks, factors) in outputs.items():
        error = np.square(target - (low + codes * scale + correction)).sum()
        print(f"{arm:7s} {height}x{width} ranks={ranks}, "
              f"factors={factors.nbytes} bytes, {factors.size} MAC/token, SSE={error:.6f}")


if __name__ == "__main__":
    demo()
