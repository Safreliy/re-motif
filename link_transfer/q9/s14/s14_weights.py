"""Основные матрицы g64 и двухкнижный VQ с 2D-векторами."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

ROWS, COLS, GROUP = 3072, 1024, 64
GROUPS = COLS // GROUP
TILE_ROWS = 4
TILES = ROWS // TILE_ROWS
TILE_GROUPS = TILE_ROWS * GROUPS
TILE_VECTORS = TILE_ROWS * COLS // 2
SELECTED_TILES = TILES // 8
SCALAR_BITS = {"gate": 3, "up": 4}
SECOND_BITS = {"gate": 4, "up": 6}


def key(layer, side):
    return f"model.layers.{layer}.mlp.{side}_proj.weight"


def pack_ids(values, bits):
    raw = values.detach().numpy()
    if raw.size % 8 or not 1 <= bits <= 8 or np.any(raw < 0) or np.any(raw >= (1 << bits)):
        raise ValueError("Недопустимые коды")
    raw = raw.astype(np.uint64).reshape(-1, 8)
    words = np.bitwise_or.reduce(raw << (bits * np.arange(8, dtype=np.uint64)), axis=1)
    return words.astype("<u8", copy=False).view(np.uint8).reshape(-1, 8)[:, :bits].tobytes()


def unpack_ids(raw, bits, shape):
    size = int(np.prod(shape))
    if size % 8 or len(raw) != size * bits // 8 or not 1 <= bits <= 8:
        raise ValueError("Длина секции кодов")
    words = np.zeros((size // 8, 8), dtype=np.uint8)
    words[:, :bits] = np.frombuffer(raw, np.uint8).reshape(-1, bits)
    values = (words.view("<u8") >> (bits * np.arange(8, dtype=np.uint64))) & ((1 << bits) - 1)
    return torch.from_numpy(values.astype(np.uint8).reshape(shape))


def quantize(weight, bits):
    groups = weight.float().reshape(-1, GROUPS, GROUP)
    low = groups.amin(-1)
    span = groups.amax(-1) - low
    step = (span / ((1 << bits) - 1)).clamp_min(1e-8).bfloat16().float()
    offset = low.bfloat16().float()
    codes = ((groups - low[..., None]) / step[..., None]).round().clamp(0, (1 << bits) - 1)
    return codes.to(torch.uint8), torch.stack((offset, step), dim=-1)


def scalar_weight(codes, affine):
    return (affine[..., :1] + codes * affine[..., 1:]).reshape(-1, COLS)


def stored_precision(value, dtype):
    return value.detach().to(dtype).float() + (value - value.detach())


def gather(book, ids):
    return book.gather(1, ids.long()[..., None].expand(-1, -1, 2))


def nearest(values, centers):
    return (centers.square().sum(-1)[:, None] - 2 * (values @ centers.transpose(1, 2))).argmin(-1)


def fit_book(values, size, iterations=7, centers=None):
    if centers is None:
        sample = torch.linspace(0, values.shape[1] - 1, size).long()
        centers = values[:, sample].clone()
    for _ in range(iterations):
        ids = nearest(values, centers)
        counts = centers.new_zeros(centers.shape[:2])
        counts.scatter_add_(1, ids, torch.ones_like(values[..., 0]))
        sums = torch.zeros_like(centers)
        sums.scatter_add_(1, ids[..., None].expand(-1, -1, 2), values)
        centers = torch.where(counts[..., None] > 0, sums / counts[..., None].clamp_min(1), centers)
    centers = centers.half().float()
    return centers, nearest(values, centers)


@dataclass(frozen=True)
class Tiles:
    first: torch.Tensor
    second: torch.Tensor
    scales: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor

    def subset(self, rows):
        return Tiles(*(value[rows] for value in (self.first, self.second, self.scales, self.a, self.b)))

    def decode(self):
        vectors = (gather(self.first, self.a) + gather(self.second, self.b))
        real, imag = vectors.reshape(-1, TILE_GROUPS, GROUP // 2, 2).unbind(-1)
        ar, ai = self.scales.unbind(-1)
        ar, ai = ar[..., None], ai[..., None]
        return torch.stack((ar * real - ai * imag, ai * real + ar * imag), -1).reshape(-1, COLS)


@torch.no_grad()
def fit_tiles(weight, second_bits):
    """Одинаковое начальное приближение и два чередующихся шага для всех плиток."""
    vectors = weight.float().reshape(-1, TILE_GROUPS, GROUP // 2, 2)
    if second_bits not in (4, 6):
        raise ValueError("Недопустимая ширина второй книги")
    levels = 1 << second_bits
    all_tiles = []
    for batch in vectors.split(16):
        amplitude = batch.square().mean(dim=(-1, -2)).clamp_min(1e-12).sqrt()
        values = (batch / amplitude[..., None, None]).flatten(1, 2)
        first, a = fit_book(values, 16)
        second, b = fit_book(values - gather(first, a), levels)
        for _ in range(2):
            first, a = fit_book(values - gather(second, b), 16, iterations=2, centers=first)
            second, b = fit_book(values - gather(first, a), levels, iterations=2, centers=second)
        paired = (gather(first, a) + gather(second, b)).reshape_as(batch)
        px, py = paired.unbind(-1)
        tx, ty = batch.unbind(-1)
        energy = (px.square() + py.square()).sum(-1).clamp_min(1e-12)
        scales = torch.stack(((px * tx + py * ty).sum(-1), (px * ty - py * tx).sum(-1)), -1)
        scales = (scales / energy[..., None]).half().float()
        all_tiles.append((first, second, scales, a.to(torch.uint8), b.to(torch.uint8)))
    return Tiles(*(torch.cat(parts) for parts in zip(*all_tiles)))


@dataclass(frozen=True)
class Branch:
    tile_mask: torch.Tensor             # По номерам плиток исходной матрицы.
    promoted: torch.Tensor              # По обычным строкам в физическом порядке.
    codes: torch.Tensor
    affine: torch.Tensor
    tiles: Tiles | None = None

    @property
    def replaced(self):
        return self.tile_mask.repeat_interleave(TILE_ROWS)

    def weight(self):
        ordinary = scalar_weight(self.codes, self.affine)
        if self.tiles is None:
            return ordinary
        replaced = self.replaced
        out = ordinary.new_empty((ROWS, COLS))
        out[~replaced] = ordinary
        out[replaced] = self.tiles.decode()
        return out


def make_branch(low, high, promoted, tile_mask=None, candidates=None):
    if tile_mask is None:
        tile_mask = torch.zeros(TILES, dtype=torch.bool)
    kept = ~tile_mask.repeat_interleave(TILE_ROWS)
    if (promoted & ~kept).any():
        raise ValueError("Повышение на заменённой строке")
    codes = low[0][kept].clone()
    affine = low[1][kept].clone()
    codes[promoted[kept]] = high[0][promoted]
    affine[promoted[kept]] = high[1][promoted]
    tiles = candidates.subset(tile_mask) if bool(tile_mask.any()) else None
    return Branch(tile_mask.clone(), promoted[kept], codes, affine, tiles)


class TrainBranch(nn.Module):
    def __init__(self, branch, train_books=True):
        super().__init__()
        self.initial = branch
        self.scalar_delta = nn.Parameter(torch.zeros_like(branch.affine))
        if branch.tiles is not None:
            self.complex_delta = nn.Parameter(torch.zeros_like(branch.tiles.scales))
            self.first_delta = nn.Parameter(torch.zeros_like(branch.tiles.first), requires_grad=train_books)
            self.second_delta = nn.Parameter(torch.zeros_like(branch.tiles.second), requires_grad=train_books)

    def records(self):
        base = self.initial
        offset, step = base.affine.unbind(-1)
        offset_delta, step_delta = self.scalar_delta.unbind(-1)
        affine = torch.stack((offset + step * offset_delta, step * step_delta.exp()), -1)
        affine = stored_precision(affine, torch.bfloat16)
        tiles = base.tiles
        if tiles is not None:
            magnitude = tiles.scales.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scales = stored_precision(tiles.scales + magnitude * self.complex_delta, torch.float16)
            first = stored_precision(tiles.first + self.first_delta, torch.float16)
            second = stored_precision(tiles.second + self.second_delta, torch.float16)
            tiles = Tiles(first, second, scales, tiles.a, tiles.b)
        return Branch(base.tile_mask, base.promoted, base.codes, affine, tiles)


class Student(nn.Module):
    def __init__(self, branches, train_books=True):
        super().__init__()
        self.layers = tuple(sorted({layer for layer, _ in branches}))
        self.pairs = tuple((layer, side) for layer in self.layers for side in ("gate", "up"))
        self.branches = nn.ModuleList([TrainBranch(branches[pair], train_books) for pair in self.pairs])

    def records(self):
        return {pair: branch.records() for pair, branch in zip(self.pairs, self.branches)}

    def weights(self):
        return {pair: branch.weight() for pair, branch in self.records().items()}
