"""Balanced relation probe. No CIFAR inputs, no file access, no random labels."""
from itertools import combinations, product
import numpy as np


def relations():
    """Return train and novel combinations as NCHW float32, labels and quartet IDs."""
    palette = np.array(list(product([-1., 1.], repeat=3)), np.float32)
    pairs = list(combinations(range(len(palette)), 2))
    # Complete color pairs partitioned by XOR. Every color in both partitions.
    groups = {name: [] for name in ("train", "position", "colors", "both")}
    for d in (1, 2, 3):
        for y, x in product(range(8-d), repeat=2):
            for a, b in pairs:
                group = ("train", "position", "colors", "both")[
                    int((3*y+x+d) % 4 == 0) + 2*int(a ^ b in (3, 6))]
                groups[group].append((x, y, d, a, b))
    result = {}
    for group, ids in groups.items():
        xx = np.zeros((len(ids), 4, 3, 8, 8), np.float32)
        for i, (x, y, d, a, b) in enumerate(ids):
            for r, c in product(range(2), repeat=2):
                pair = [a,b]
                xx[i, :, :, y+r*d, x+c*d] = palette[[pair[k] for k in (r, 1-r, c, 1-c)]]
        xx = xx.reshape(-1, 3, 8, 8)
        assert np.array_equal(xx[::4]+xx[1::4], xx[2::4]+xx[3::4])
        result[group] = (xx.repeat(4, 2).repeat(4, 3),
                         np.tile([0, 0, 1, 1], len(ids)), np.asarray(ids))
    return result


def score(y, logits):
    pred = logits.argmax(axis=1)
    hit = (pred == y).reshape(-1, 4)
    return dict(n=len(y), accuracy=float(hit.mean()), complete=float(hit.all(axis=1).mean()),
                by_class=[float(hit[:, j:j+2].mean()) for j in [0, 2]])


if __name__ == "__main__":
    data = relations()
    train = data["train"][2]
    for key, (x,y,ids) in data.items():
        for cols, novel in ((slice(3), ("position","both")), (slice(3,None), ("colors","both"))):
            overlap = set(map(tuple, train[:,cols])) & set(map(tuple, ids[:,cols]))
            assert bool(overlap) == (key not in novel)
        # Arbitrary nonlinear local response depending on absolute position.
        w = np.random.default_rng(4).normal(size=(3,8,8))
        phi = np.cos(x[:,:,::4,::4]+w)
        assert np.allclose(phi[::4]+phi[1::4], phi[2::4]+phi[3::4])
        print(key, x.shape, np.bincount(y))
