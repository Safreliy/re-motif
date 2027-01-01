"""S17 byte LM. Transformer, product VQ and stored-precision STE adapted from S16."""
import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURE = {"width": 48, "ff_width": 96, "heads": 4, "layers": 2, "seq": 48}
WIDTH, FF, SEQ = 48, 96, 48
TILE_ROWS, LEVELS, LANES, PROJECTIONS, GROUP = 8, 16, 2, 4, 64
TILES = FF // TILE_ROWS
VECTORS = TILE_ROWS * WIDTH // 2
TILE_BOOK = (TILES, LANES, LEVELS)
ROUTER_SHAPE = (PROJECTIONS, *TILE_BOOK)
INVENTORY = PROJECTIONS * TILES * LANES * LEVELS
SHARED_TILES = 6
MODES = ("local", "static", "live", "random", "scalar")


def stored_fp16(value):
    return value.detach().half().float() + (value - value.detach())


def gather(book, ids):
    return book.gather(-2, ids.long()[..., None].expand(*ids.shape, 2))


def nearest(values, centers):
    return (centers.square().sum(-1).unsqueeze(-2)
            - 2 * (values @ centers.transpose(-2, -1))).argmin(-1)


def fit_book(values, size, iterations=7, centers=None):
    if centers is None:
        sample = torch.linspace(0, values.shape[-2] - 1, size).long()
        centers = values[:, sample].clone()
    for _ in range(iterations):
        ids = nearest(values, centers)
        counts = centers.new_zeros(centers.shape[:-1])
        counts.scatter_add_(-1, ids, torch.ones_like(values[..., 0]))
        sums = torch.zeros_like(centers)
        sums.scatter_add_(-2, ids[..., None].expand(*ids.shape, 2), values)
        centers = torch.where(counts[..., None] > 0, sums / counts[..., None].clamp_min(1), centers)
    centers = centers.half().float()
    return centers, nearest(values, centers)


def materialize(vectors, scales):
    return (vectors.sum(dim=-3).reshape(-1, GROUP) * scales[:, None]).reshape(FF, WIDTH)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.gate = nn.Linear(WIDTH, FF, bias=False)
        self.up = nn.Linear(WIDTH, FF, bias=False)
        self.down = nn.Linear(FF, WIDTH, bias=False)

    def forward(self, hidden, books=None, track_residual=False):
        batch, length, width = hidden.shape
        qkv = self.qkv(self.norm1(hidden)).reshape(batch, length, 3, ARCHITECTURE["heads"], width // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = hidden + self.out(context.transpose(1, 2).reshape(batch, length, width))
        features = self.norm2(hidden)
        if books is None:
            gate, up = self.gate(features), self.up(features)
        else:
            gate = self.gate(features, books[0], track_residual)
            up = self.up(features, books[1], track_residual)
        return hidden + self.down(F.silu(gate) * up)


class ByteLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, WIDTH)
        self.position = nn.Embedding(SEQ, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(ARCHITECTURE["layers"]))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 256, bias=False)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.embed(tokens) + self.position(positions)
        books = self.books_for_forward()
        track_residual = self.training and torch.is_grad_enabled() and getattr(self, "track_residual", False)
        for index, block in enumerate(self.blocks):
            pair = None if books is None else books[2 * index:2 * index + 2]
            hidden = block(hidden, pair, track_residual)
        return self.head(self.norm(hidden))

    def books_for_forward(self):
        return None

    def projections(self):
        for i, block in enumerate(self.blocks):
            for name in ("gate", "up"):
                yield f"blocks.{i}.{name}", block, name

    def projection_modules(self):
        return [getattr(block, name) for _, block, name in self.projections()]


class RoutedLinear(nn.Module):
    def __init__(self, ids, base_scale, learned):
        super().__init__()
        self.register_buffer("ids", ids.clone())
        self.register_buffer("base_scale", base_scale.clone())
        self.scale_delta = nn.Parameter(torch.zeros(FF * WIDTH // GROUP))
        logits = 0.01 * F.one_hot(ids, LEVELS).float() if learned else None
        self.register_parameter("logits", nn.Parameter(logits) if learned else None)
        self.register_buffer("residual_ema", torch.zeros(*TILE_BOOK, 2), persistent=False)
        self.register_buffer("residual_size_ema", torch.zeros(TILE_BOOK), persistent=False)
        self._vectors = None

    def scale(self):
        return stored_fp16(self.base_scale * self.scale_delta.exp())

    def forward(self, features, book, track_residual):
        vectors = gather(book, self.ids)
        if self.logits is not None and torch.is_grad_enabled():
            soft = self.logits.softmax(-1)
            vectors = vectors + (soft - soft.detach()) @ book.detach()
        if track_residual:
            vectors.retain_grad()
            self._vectors = vectors
        return F.linear(features, materialize(vectors, self.scale()))

    @torch.no_grad()
    def record_residual(self, decay):
        vectors = self._vectors
        if vectors is None or vectors.grad is None:
            raise RuntimeError("Missing routed-vector gradient")
        gradient = -vectors.grad
        examples = gradient.new_zeros(TILE_BOOK)
        examples.scatter_add_(-1, self.ids, torch.ones_like(gradient[..., 0]))
        aggregate = gradient.new_zeros(*TILE_BOOK, 2)
        aggregate.scatter_add_(-2, self.ids[..., None].expand_as(gradient), gradient)
        residual = aggregate / examples.clamp_min(1)[..., None]
        self.residual_ema.lerp_(residual, 1 - decay)
        self.residual_size_ema.lerp_(residual.norm(dim=-1), 1 - decay)
        self._vectors = None

    @torch.no_grad()
    def retrace(self):
        if self.logits is None:
            return 0
        revised = self.logits.argmax(-1)
        changes = int((revised != self.ids).sum())
        self.ids.copy_(revised)
        return changes


class ScalarLinear(nn.Module):
    def __init__(self, weight):
        super().__init__()
        groups = weight.detach().reshape(-1, GROUP)
        offset = groups.amin(dim=-1)
        step = ((groups.amax(dim=-1) - offset) / 15).clamp_min(1e-7)
        offset, step = offset.half().float(), step.half().float()
        codes = ((groups - offset[:, None]) / step[:, None]).round().clamp(0, 15)
        self.register_buffer("initial_affine", torch.stack((offset, step), dim=-1))
        self.register_buffer("codes", codes.to(torch.uint8))
        self.affine_delta = nn.Parameter(torch.zeros_like(self.initial_affine))

    def affine(self):
        offset, step = self.initial_affine.unbind(-1)
        a, b = self.affine_delta.unbind(-1)
        return stored_fp16(torch.stack((offset + a * step, step * b.exp()), dim=-1))

    def forward(self, features):
        return F.linear(features, scalar_weight(self.codes, self.affine()))


def scalar_weight(codes, affine):
    return (codes * affine[:, 1:] + affine[:, :1]).reshape(FF, WIDTH)


class RoutedLM(ByteLM):
    def __init__(self, mode, learned):
        super().__init__()
        if mode not in MODES or (mode == "scalar" and learned):
            raise ValueError("Unknown arm")
        self.mode = mode
        self.learned = learned
        self.track_residual = mode in ("live", "random")
        if mode == "scalar":
            for _, block, name in self.projections():
                setattr(block, name, ScalarLinear(getattr(block, name).weight))
            return

        dense = torch.stack([part.weight.detach() for part in self.projection_modules()])
        amplitudes = dense.square().mean(dim=(1, 2)).sqrt()
        values = (dense / amplitudes[:, None, None]).reshape(1, -1, 2)
        first, a = fit_book(values, LEVELS)
        second, b = fit_book(values - gather(first, a), LEVELS)
        first, a = fit_book(values - gather(second, b), LEVELS, iterations=2, centers=first)
        second, b = fit_book(values - gather(first, a), LEVELS, iterations=2, centers=second)
        # Pooled centroids establish exactly the same effective starting weights in the six VQ arms.
        books = torch.cat((first, second)).reshape(1, 1, LANES, LEVELS, 2)
        self.bank = nn.Parameter(books.expand(*ROUTER_SHAPE, 2).reshape(INVENTORY, 2).clone())
        router = torch.arange(INVENTORY).reshape(ROUTER_SHAPE)
        if mode != "local":
            router[1:, :SHARED_TILES] = router[0, :SHARED_TILES].clone()
        self.register_buffer("router", router)
        ids = torch.stack((a.reshape(PROJECTIONS, TILES, VECTORS),
                           b.reshape(PROJECTIONS, TILES, VECTORS)), dim=2)
        for index, (_, block, name) in enumerate(self.projections()):
            setattr(block, name, RoutedLinear(ids[index], amplitudes[index].half().float(), learned))

    def books_for_forward(self):
        if self.mode == "scalar":
            return None
        return stored_fp16(self.bank)[self.router]

    def topology(self):
        return self.router.reshape(-1)

    def hard_ids(self):
        return torch.stack([part.ids for part in self.projection_modules()])

    def retrace(self):
        return sum(part.retrace() for part in self.projection_modules())

    def record_residual(self, decay):
        for part in self.projection_modules():
            part.record_residual(decay)
