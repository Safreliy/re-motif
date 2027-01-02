"""Address geometry of the pinned S20 grid, with no panel access."""

from hashlib import sha256
import math

import torch

from a_base import DEPTH, DIM, SHAPE, WIDTH, tensor_sha


def projection(tensor, direction):
    return tensor.reshape(DEPTH, 2, WIDTH // 4, *tensor.shape[1:])[:, direction].flatten(0, 1)


def encode_bins(xy):
    x, y = xy.long().unbind(-1)
    return torch.stack(((x >> 2) + (y & 12), (x & 3) + ((y & 3) << 2)), 1)


def decode_bins(indices):
    high, low = indices.long().unbind(1)
    x = ((high & 3) << 2) + (low & 3)
    y = (high & 12) + (low >> 2)
    return torch.stack((x, y), -1)


def weighted_fraction(numerator, denominator):
    return numerator / denominator if denominator else None


@torch.no_grad()
def geometry(indices, book, maps):
    """Count per-slot signed mapped transitions in double precision from paid values."""
    xy = decode_bins(indices)
    if not torch.equal(encode_bins(xy), indices):
        raise ValueError("Two-bank XY digit reconstruction differs")
    rows = {}
    for direction, name in enumerate(("up", "down")):
        local_xy, local_ids, vectors, m = (projection(x, direction)
                                          for x in (xy, indices, book.double(), maps.double()))
        hist = torch.zeros(local_ids.shape[:2] + (16,), dtype=torch.int64)
        hist.scatter_add_(2, local_ids.long(), torch.ones_like(local_ids, dtype=torch.long))
        tiles = torch.arange(len(local_ids))[:, None]

        def unmap(ids):
            h, l = ids.long().unbind(1)
            return vectors[tiles, 0, h] + vectors[tiles, 1, l]

        centers = unmap(local_ids)
        edges = int(((local_xy == 0) | (local_xy == 15)).sum())
        counts = []
        for axis in range(2):
            for sign in (-1, 1):
                moved = local_xy.clone()
                moved[..., axis] += sign
                feasible = (moved[..., axis] >= 0) & (moved[..., axis] <= 15)
                delta = unmap(encode_bins(moved.clamp(0, 15))) - centers
                decoded = (delta[..., :1] * m[:, None, 0] + delta[..., 1:] * m[:, None, 1])
                dot = (decoded * (sign * m[:, None, axis])).sum(-1)[feasible]
                counts.append(dict(axis=axis, sign=sign, feasible=dot.numel(),
                                   negative=int((dot < 0).sum()), zero=int((dot == 0).sum()),
                                   positive=int((dot > 0).sum()), sum=float(dot.sum())))
        n = sum(row["feasible"] for row in counts)
        negative = sum(row["negative"] for row in counts)
        possible = local_xy.numel() * 2
        assert n + edges == possible
        used = int((hist > 0).sum())
        rows[name] = dict(edges=edges, xy_components=local_xy.numel(), edge_fraction=edges / local_xy.numel(),
                          codes_used=used, codes_possible=hist.numel(), code_fraction=used / hist.numel(),
                          code_histograms_by_bank=hist.sum(0).tolist(),
                          negative_neighbors=negative, feasible_neighbors=n,
                          negative_neighbor_fraction=weighted_fraction(negative, n), neighbors=counts)
    return rows


def churn(previous, current, direction):
    old = projection(previous, direction)
    new = projection(current, direction)
    return dict(changed_addresses=int((old != new).sum()), addresses=new.numel(),
                changed_slots=int((old != new).any(1).sum()), slots=new.shape[0] * new.shape[2])


def rms(tensor):
    return math.sqrt(float(tensor.detach().double().square().mean()))


def independent_scalar_check(indices, book, maps):
    """Check bank layout and projection sign with a separately spelled scalar decoder."""
    spot = []
    for layer in range(DEPTH):
        for direction in range(2):
            tile = (layer * 2 + direction) * WIDTH // 4 + 19
            m = maps[tile].tolist()
            for slot in (17, 103, 243):
                a, b = (int(v) for v in indices[tile, :, slot])
                x, y = 4 * (a % 4) + b % 4, 4 * (a // 4) + b // 4
                for axis, value in enumerate((x, y)):
                    for sign in (-1, 1):
                        nx = x + (sign if axis == 0 else 0)
                        ny = y + (sign if axis == 1 else 0)
                        if value + sign not in range(16):
                            continue
                        h, l = nx // 4 + 4 * (ny // 4), nx % 4 + 4 * (ny % 4)
                        old = (book[tile, 0, a] + book[tile, 1, b]).double()
                        nxt = (book[tile, 0, h] + book[tile, 1, l]).double()
                        scalar = [sum(float(nxt[i] - old[i]) * m[i][j] for i in range(2))
                                  for j in range(2)]
                        vector = (nxt - old) @ maps[tile].double()
                        dot = sum(scalar[j] * sign * m[axis][j] for j in range(2))
                        assert math.isclose(dot, float(vector @ (sign * maps[tile, axis].double())),
                                            rel_tol=1e-12, abs_tol=1e-15)
                        spot.append(f"{tile}/{slot}/{axis}/{sign}/{dot.hex()}\n")
    return dict(count=len(spot), sha256=sha256("".join(spot).encode()).hexdigest())


@torch.no_grad()
def inspect_packed(base):
    return dict(projections=geometry(base.indices, base.book, base.maps),
                scalar_checks=independent_scalar_check(base.indices, base.book, base.maps),
                decoded_ffn_sha256=tensor_sha([base.weights]))
